"""End to end: profile -> extract -> trends -> feature ladder -> report. Writes results/.

The ladder runs on two framings of the same rows, folds and holdout:
- full_text:       the whole review. The rating is mostly *said* in the text, so text features near-saturate.
- first_25_words:  only the opening 25 words, where reviewers usually describe the situation, not the verdict.
                   Text helps less here, so it is the fairer test of whether LLM fields add anything.
"""
import argparse
import json
import time
from pathlib import Path

from matplotlib import pyplot as plt

import data
import extract
import ladder
import llm
import report
import trends

plt.switch_backend("Agg")
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "font.family": "serif"})

ROOT = Path(__file__).parent
TARGET = "rating <= 4"
FRAMINGS = {"full_text": (None, extract.BATCH), "first_25_words": (25, 50)}  # (words kept, reviews per LLM call)


def first_words(s, n):
    return s.str.split().str[:n].str.join(" ")


def answer_models():
    """How many stored LLM answers each model wrote (the bridge records it per answer)."""
    from collections import Counter
    from bridge import ANSWERS
    return dict(Counter(json.loads(f.read_text())["model"] for f in ANSWERS.glob("*.json")))


def per_point(cost, delta, digits=0):
    """Estimated tokens (or USD) per +0.01 holdout AUC; None when the rung did not add AUC."""
    return None if cost is None or delta <= 0 else round(cost / (delta * 100), digits)


def main(n=None, out=ROOT / "results", labels=ROOT / "data" / "labels.csv", log=print):
    t0 = time.time()
    out.mkdir(parents=True, exist_ok=True)
    (out / "figures").mkdir(exist_ok=True)
    llm.CACHE_DIR = out / "cache"
    llm.reset_usage()
    llm.MISSES.clear()

    df = data.load(n)
    y = (df.rating <= 4).astype(int).to_numpy()
    tr, te, folds = ladder.split(y)
    log(f"{len(df)} reviews, {y.mean():.1%} low-rated; train {len(tr)}, holdout {len(te)}")

    log("1/5 profile")
    before = dict(llm.usage)
    try:
        prof = extract.profile(df.drop(columns=["usefulCount"]))
        extract.save(prof, out / "profile.json")
    except llm.Pending:
        prof = None
    tokens = {"profile": llm.tokens_since(before)}

    log("2/5 extract + embed, per framing")
    views = {}
    for name, (words, batch) in FRAMINGS.items():
        dff = df if words is None else df.assign(review=first_words(df.review, words))
        before = dict(llm.usage)
        fields = extract.extract(dff, batch)
        tokens[f"extract.{name}"] = llm.tokens_since(before)
        before = dict(llm.usage)
        emb = llm.embed_all(dff.review.str[:extract.MAX_CHARS].tolist())
        tokens[f"embed.{name}"] = llm.tokens_since(before)
        fields.to_csv(out / f"llm_fields_{name}.csv", index=False)
        views[name] = (dff, fields, emb)
    _, fields_full, emb_full = views["full_text"]
    kappa = extract.kappa(fields_full, labels)

    log("3/5 trends")
    before = dict(llm.usage)
    topic_of, topic_list = trends.topics(df, emb_full)
    tokens["topic_names"] = llm.tokens_since(before)
    if llm.MISSES:
        log(f"{len(llm.MISSES)} LLM requests pending: answer them (python bridge.py status), then rerun.")
        return None
    topic_list, window = trends.emerging(df, topic_of, topic_list)
    trends.plot_share(df, topic_of, topic_list, out / "figures" / "topic_share.png")

    log("4/5 ladder")
    framings, results = {}, {}
    for name, (dff, fields, emb) in views.items():
        log(f"  {name}")
        res = ladder.run(dff, emb, fields, prof.features, y, tr, te, folds, log)
        cost = {"embeddings": tokens[f"embed.{name}"], "llm_fields": tokens[f"extract.{name}"],
                "llm_proposed": tokens["profile"]}
        for r in res["rungs"]:
            if r["rung"] in cost:
                t = cost[r["rung"]]
                r |= {"est_tokens": t["est_tokens"], "est_usd": t["est_usd"],
                      "tokens_per_0.01_auc": per_point(t["est_tokens"], r["delta_auc"]["point"]),
                      "usd_per_0.01_auc": per_point(t["est_usd"], r["delta_auc"]["point"], 4)}
        results[name] = res
        framings[name] = {"ladder": res["rungs"], "proposed_features": {"kept": res["kept"], "log": res["log"]},
                          "extraction_missing_rows": int(fields.sentiment.isna().sum())}
    ladder.plot_ladder({k: v["ladder"] for k, v in framings.items()}, out / "figures" / "ladder.png")

    full = results["full_text"]
    if kappa["unreliable"]:
        sens = ladder.sensitivity(full, kappa["unreliable"], y, tr, te, folds)
    else:
        sens = {"skipped": "no field below kappa 0.6" if kappa["n_labeled"] else "no hand labels yet"}
    shap_top, shap_blocks = ladder.explain(full["model"], full["X"][te], full["names"], out / "figures" / "shap.png")
    calib = ladder.calibration(y[te], full["probs"][-1], out / "figures" / "calibration.png")
    n_failures = report.failures(df, y, te, full["probs"][-1], fields_full, extract.labeled(fields_full, labels),
                                 out / "failures.md")

    metrics = {
        "data": {"source": "UCI Drug Review (Drugs.com)", "target": TARGET, "n_rows": len(df), "n_train": len(tr),
                 "n_holdout": len(te), "holdout_positives": int(y[te].sum()), "pos_rate": round(float(y.mean()), 4),
                 "date_from": str(df.date.min().date()), "date_to": str(df.date.max().date())},
        "profile": prof.model_dump(),
        "kappa": kappa,
        "trends": {"window": window, "topics": topic_list},
        "framings": framings,
        "sensitivity_unreliable_fields": sens,
        "shap": {"top": shap_top, "by_block": shap_blocks},
        "calibration": calib,
        "failures_written": n_failures,
    }
    log("5/5 report")
    before = dict(llm.usage)
    try:
        metrics["report_check"] = report.write(metrics, out / "report.md")
    except llm.Pending:
        log("1 LLM request pending (the report): answer it, then rerun.")
        return None
    tokens["report"] = llm.tokens_since(before)
    metrics["llm_tokens_by_stage"] = tokens
    metrics["llm_usage"] = dict(llm.usage) | {"est_usd": llm.usd(llm.usage["est_in_tokens"], llm.usage["est_out_tokens"],
                                                                 llm.usage["est_embed_tokens"])}
    metrics["models"] = {"complete": llm.COMPLETE_MODEL, "embed": llm.EMBED_MODEL, "answers_by_model": answer_models()}
    metrics["runtime_s"] = round(time.time() - t0, 1)
    (out / "metrics.json").write_text(json.dumps(metrics, indent=2, default=str))
    log(f"done in {metrics['runtime_s']}s; llm usage {metrics['llm_usage']}")
    return metrics


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, help="use only the first N sample rows (cheap dry run)")
    main(ap.parse_args().n)
