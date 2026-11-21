"""Runs the whole pipeline on 300 real rows with deterministic fake LLM functions. No API, no network.

    python test_smoke.py      (or: pytest test_smoke.py)
"""
import hashlib
import math
import re
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

import extract
import ladder
import llm
import run
import trends

N = 300
NEG = re.compile(r"\b(worse|worst|terrible|horrible|awful|stopped|quit|never|nothing)\b", re.I)


def fake_complete(prompt, system=None, schema=None):
    if schema is extract.Profile:
        f = extract.FeatureIdea
        return extract.Profile(
            hypotheses=[extract.Hypothesis(statement="Long reviews skew negative", how_to_test="length vs rating")],
            features=[
                f(name="review_len", rationale="", code="def feature(df):\n    return df.review.str.len()"),
                f(name="exclaims", rationale="", code="def feature(df):\n    return df.review.str.count('!')"),
                f(name="imports", rationale="", code="import os\ndef feature(df):\n    return os.getcwd()"),
                f(name="dunder", rationale="", code="def feature(df):\n    return df.__class__"),
                f(name="writes", rationale="", code="def feature(df):\n    df.to_csv('x.csv')\n    return df.index"),
                f(name="constant", rationale="", code="def feature(df):\n    return pd.Series(1, index=df.index)"),
            ])
    if schema is extract.ExtractBatch:
        items = re.findall(r"\[id=(\d+)\] ([^\n]*)", prompt)
        recs = []
        for i, (rid, text) in enumerate(items):
            if i == 0 and "drop-me" not in fake_complete.__dict__:  # drop one id once: exercises the missing path
                fake_complete.__dict__["drop-me"] = rid
                continue
            neg = bool(NEG.search(text))
            recs.append(extract.ReviewFields(
                id=int(rid), sentiment="negative" if neg else "positive", effectiveness="none" if neg else "full",
                side_effects=["nausea"] if "nausea" in text.lower() else [], severity="moderate" if neg else "none",
                discontinued="stopped" in text.lower()))
        return extract.ExtractBatch(reviews=recs)
    if schema is trends.TopicName:
        h = hashlib.md5(prompt.encode()).hexdigest()[:6]
        return trends.TopicName(name=f"topic {h}", description="fake")
    assert schema is None  # the report
    return ("## Summary\nThe ladder goes from {{full.tabular.holdout_auc}} to {{full.llm_proposed.holdout_auc}} "
            "on {{n_holdout}} rows, a 42% jump. {{no.such.key}}\n## Caveats\nSmall sample.")


def fake_embed(texts):
    return [np.random.default_rng(int(hashlib.md5(t.encode()).hexdigest()[:8], 16)).normal(size=16).tolist()
            for t in texts]


def test_sandbox():
    df = pd.DataFrame({"drugName": ["a", "b"], "condition": ["x", None], "review": ["hi!", "ok"],
                       "date": pd.to_datetime(["2017-01-01", "2017-02-01"])})
    assert list(ladder.run_feature("def feature(df):\n    return df.review.str.count('!')", df)) == [1, 0]
    for bad in ["import os\ndef feature(df): return 1", "def feature(df): return df.__dict__",
                "def feature(df): return eval('1')", "def feature(df): return pd.read_csv('/etc/hosts')",
                "def feature(df): return np.load('x')", "def f(df): return df.index"]:
        try:
            ladder.run_feature(bad, df)
            raise AssertionError(f"sandbox let through: {bad!r}")
        except ValueError:
            pass
    old, ladder.TIMEOUT_S = ladder.TIMEOUT_S, 1
    try:
        ladder.run_feature("def feature(df):\n    while True:\n        pass", df)
        raise AssertionError("timeout did not fire")
    except TimeoutError:
        pass
    finally:
        ladder.TIMEOUT_S = old


def test_render_strips_model_numbers():
    from report import render
    text, check = render("AUC rose by 0.05 to {{a}} in 2017.", {"a": "0.812"})
    assert text == "AUC rose by [?] to 0.812 in [?].", text
    assert check == {"stray_numbers_replaced": 2, "unknown_placeholders": 0}


def test_smoke():
    patches = [(llm, "complete", fake_complete), (llm, "embed", fake_embed)]
    saved = [(m, k, getattr(m, k)) for m, k, _ in patches]
    for m, k, v in patches:
        setattr(m, k, v)
    ladder.XGB["n_estimators"], ladder.BOOT = 50, 200  # speed only; the code paths are the same
    try:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp)
            m = run.main(N, out=out, labels=out / "none.csv", log=lambda *_: None)

            assert set(m["framings"]) == {"full_text", "first_25_words"}
            for fr in m["framings"].values():
                rungs = fr["ladder"]
                assert [r["rung"] for r in rungs] == ["tabular", "tfidf", "embeddings", "llm_fields", "llm_proposed"]
                for r in rungs:
                    assert all(0 <= r[k] <= 1 for k in ("cv_auc", "holdout_auc", "holdout_pr_auc"))
                    lo, hi = r["holdout_auc_ci"]
                    assert 0 <= lo <= hi <= 1
                for r in rungs[1:]:
                    assert 0 <= r["delta_auc"]["p_gt_0"] <= 1
                    assert r["verdict"] in ("lift", "loss", "no detectable lift")
                for r in rungs[2:]:
                    assert r["est_tokens"] > 0 and "tokens_per_0.01_auc" in r
                status = {e["name"]: e["status"] for e in fr["proposed_features"]["log"]}
                assert {status[k] for k in ("imports", "dunder", "writes", "constant")} == {"rejected"}, status
                assert status["review_len"] in ("kept", "dropped")
            assert m["framings"]["full_text"]["extraction_missing_rows"] == 1

            k = min(trends.K, N // 10)
            calls = 1 + math.ceil(N / extract.BATCH) + math.ceil(N / run.FRAMINGS["first_25_words"][1]) + k + 1
            assert m["llm_usage"]["complete_calls"] == calls, m["llm_usage"]
            assert m["llm_usage"]["embed_calls"] == 2 * math.ceil(N / llm.EMBED_BATCH)

            rep = (out / "report.md").read_text()
            assert "[?]" in rep and "{{" not in rep and m["report_check"]["stray_numbers_replaced"] == 1
            assert m["report_check"]["unknown_placeholders"] == 1
            assert f"{m['framings']['full_text']['ladder'][0]['holdout_auc']:.3f} [" in rep
            assert m["sensitivity_unreliable_fields"] == {"skipped": "no hand labels yet"}
            for f in ("topic_share", "ladder", "shap", "calibration"):
                assert (out / "figures" / f"{f}.png").stat().st_size > 0
            assert (out / "profile.json").exists() and (out / "metrics.json").exists()
            gallery = (out / "failures.md").read_text()
            assert 5 <= gallery.count("\n### ") == m["failures_written"] <= 8, m["failures_written"]

            # hand labels = LLM labels, except two flipped sentiments and a severity column the LLM never agrees with
            fields = pd.read_csv(out / "llm_fields_full_text.csv").dropna(subset=["sentiment"]).head(30)
            labels = fields[["id"] + extract.LABEL_FIELDS].copy()
            labels.loc[labels.index[:2], "sentiment"] = "mixed"
            labels["severity"] = "mild"
            labels["discontinued"] = labels.discontinued.astype(str)
            labels.to_csv(out / "labels.csv", index=False)

            # rerun with labels: only the report is re-asked (its facts now include kappa), the rest is cached
            m2 = run.main(N, out=out, labels=out / "labels.csv", log=lambda *_: None)
            assert m2["llm_usage"]["complete_calls"] == 1 and m2["llm_usage"]["embed_calls"] == 0
            same = [k for k in m["llm_tokens_by_stage"] if k != "report"]  # cache hits are still costed
            assert all(m2["llm_tokens_by_stage"][k] == m["llm_tokens_by_stage"][k] for k in same)
            assert m2["framings"] == m["framings"]
            kap = m2["kappa"]
            assert kap["n_labeled"] == 30 and kap["sentiment"]["agreement"] == round(28 / 30, 3), kap
            assert kap["severity"]["reliable"] is False and "severity" in kap["unreliable"]
            assert kap["effectiveness"]["kappa"] == 1.0 and kap["effectiveness"]["reliable"]
            sens = m2["sensitivity_unreliable_fields"]
            assert "llm:severity" in sens["excluded_columns"] and 0 <= sens["holdout_auc"] <= 1
            assert "Extraction disagreement" in (out / "failures.md").read_text()
    finally:
        for mod, key, val in saved:
            setattr(mod, key, val)
        ladder.XGB["n_estimators"], ladder.BOOT = 300, 1000


if __name__ == "__main__":
    test_sandbox()
    test_render_strips_model_numbers()
    test_smoke()
    print("smoke test passed")
