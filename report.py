"""Stage 5: LLM writes the insights prose; every number in it is injected from metrics.json.
Also writes the failure gallery (results/failures.md), selected by code.

The LLM only ever writes {{key}} placeholders. Any digit it types itself is replaced with [?] and counted,
so a model-invented statistic cannot reach the report.
"""
import re


import llm
from extract import LABEL_FIELDS

PH = re.compile(r"\{\{\s*([\w.\-=]+)\s*\}\}")
NUM = re.compile(r"\d+(?:[.,]\d+)*%?")
SHORT = {"full_text": "full", "first_25_words": "first25"}


def _ci(c):
    return f"[{c[0]:.3f}, {c[1]:.3f}]" if c else "[n/a]"


def _delta(d):
    return f"{d['point']:+.3f} (P>0 = {d['p_gt_0']:.2f})"


def facts(m):
    d = m["data"]
    f = {"n_rows": d["n_rows"], "n_holdout": d["n_holdout"], "holdout_positives": d["holdout_positives"],
         "pos_rate": f"{d['pos_rate']:.1%}", "date_from": d["date_from"], "date_to": d["date_to"],
         "brier": m["calibration"]["brier"], "recent_from": m["trends"]["window"]["recent_from"]}
    for fname, fr in m["framings"].items():
        p = SHORT[fname]
        f[f"{p}.proposed_kept"] = ", ".join(fr["proposed_features"]["kept"]) or "none"
        for r in fr["ladder"]:
            k = f"{p}.{r['rung']}"
            f[f"{k}.holdout_auc"] = f"{r['holdout_auc']:.3f} {_ci(r['holdout_auc_ci'])}"
            f[f"{k}.holdout_pr_auc"] = f"{r['holdout_pr_auc']:.3f} {_ci(r['holdout_pr_auc_ci'])}"
            if "delta_auc" in r:
                f[f"{k}.delta_auc"] = _delta(r["delta_auc"])
                f[f"{k}.verdict"] = r["verdict"]
            if "tokens_per_0.01_auc" in r:
                f[f"{k}.tokens_per_0.01_auc"] = r["tokens_per_0.01_auc"] or "n/a (no AUC gain)"
    kp = m["kappa"]
    f["kappa.n_labeled"] = kp["n_labeled"]
    f["kappa.unreliable"] = ", ".join(kp["unreliable"]) or "none"
    for fld in LABEL_FIELDS:
        if fld in kp:
            f[f"kappa.{fld}"] = f"{kp[fld]['kappa']:.2f} {_ci(kp[fld]['ci'])} (n={kp[fld]['n']})"
    f["sensitivity"] = sensitivity_line(m["sensitivity_unreliable_fields"])
    for t in m["trends"]["topics"]:
        for k in ("name", "z"):
            f[f"topic.{t['topic']}.{k}"] = t[k]
        f[f"topic.{t['topic']}.share_recent"] = f"{t['share_recent']:.1%}"
        f[f"topic.{t['topic']}.share_before"] = f"{t['share_before']:.1%}"
    for i, s in enumerate(m["shap"]["top"][:10]):
        f[f"shap.{i}.feature"] = s["feature"]
    for i, h in enumerate(m["profile"]["hypotheses"]):
        f[f"hypothesis.{i}"] = h["statement"]
    return {k: str(v) for k, v in f.items()}


def sensitivity_line(s):
    if "skipped" in s:
        return f"not run ({s['skipped']})"
    return (f"without {', '.join(s['excluded_fields'])}: holdout AUC {s['holdout_auc']:.3f} {_ci(s['holdout_auc_ci'])}, "
            f"vs all LLM fields {_delta(s['delta_auc'])}")


SYSTEM = "You write concise insight reports for a data science audience. You never state a number yourself."

PROMPT = """Write a markdown insights report (about 450 words) on this analysis of Drugs.com patient reviews.
Task: predict low rating (rating <= 4) from review text and metadata; find topics that are growing.

Feature ladder rungs, in order: tabular -> tfidf -> embeddings -> llm_fields -> llm_proposed. Each rung adds one
feature block to the previous one; same model, same folds, same holdout. It runs on two framings:
- full: the whole review. The rating is mostly said in the text, so text features near-saturate.
- first25: only the first words of each review, where the verdict is usually not yet stated. The harder test.
Each rung has a verdict from a paired bootstrap: "lift" only if the 95% CI of its AUC change excludes zero.

FACTS (key: value):
{facts}

Rules:
- Write every number, date, count or name from FACTS as a placeholder: {{{{key}}}} e.g. {{{{full.tfidf.holdout_auc}}}}.
- Never type a digit yourself, not even in headings or lists. Use bullets, not numbered lists.
- If an LLM rung's verdict is "no detectable lift", say so plainly in the Summary: the LLM fields or features add
  nothing measurable over the cheaper rungs. That is a valid finding; do not soften it or call it promising.
- Quote the token cost per AUC point for the LLM rungs.
- Sections: ## Summary, ## What moved the model, ## Harder framing, ## Extraction reliability,
  ## Emerging topics, ## Caveats.
- Do not claim causation. Hypotheses are untested unless the facts test them."""


def render(text, f):
    parts = PH.split(text)  # even = prose written by the LLM, odd = placeholder keys
    stray = unknown = 0
    for i, p in enumerate(parts):
        if i % 2:
            unknown += p not in f
            parts[i] = f.get(p, "[?]")
        else:
            stray += len(NUM.findall(p))
            parts[i] = NUM.sub("[?]", p)
    return "".join(parts), {"stray_numbers_replaced": stray, "unknown_placeholders": unknown}


def tables(m):
    rows = []
    for fname, fr in m["framings"].items():
        rows += [f"**{fname}** (kept proposed features: {', '.join(fr['proposed_features']['kept']) or 'none'})", "",
                 "| rung | holdout AUC [95% CI] | Δ AUC vs previous (P>0) | holdout PR-AUC [95% CI] | CV AUC ± sd "
                 "| verdict | est. tokens per +0.01 AUC |", "|---|---|---|---|---|---|---|"]
        for r in fr["ladder"]:
            per = r.get("tokens_per_0.01_auc", "")
            per = "n/a (no gain)" if per is None else (f"{per:,.0f}" if per != "" else "")
            rows.append(f"| {r['rung']} | {r['holdout_auc']:.3f} {_ci(r['holdout_auc_ci'])} "
                        f"| {_delta(r['delta_auc']) if 'delta_auc' in r else ''} "
                        f"| {r['holdout_pr_auc']:.3f} {_ci(r['holdout_pr_auc_ci'])} "
                        f"| {r['cv_auc']:.3f} ± {r['cv_auc_std']:.3f} | {r.get('verdict', '')} | {per} |")
        rows.append("")
    kp = m["kappa"]
    if any(f in kp for f in LABEL_FIELDS):
        rows += ["| field | n | kappa [95% CI] | agreement | reliable (≥ 0.6) |", "|---|---|---|---|---|"]
        rows += [f"| {f} | {kp[f]['n']} | {kp[f]['kappa']:.2f} {_ci(kp[f]['ci'])} | {kp[f]['agreement']:.0%} "
                 f"| {'yes' if kp[f]['reliable'] else '**no**'} |" for f in LABEL_FIELDS if f in kp]
    else:
        rows.append(f"Extraction kappa: not computed ({kp['n_labeled']} hand-labeled rows; need 10 per field).")
    rows += ["", f"Sensitivity, unreliable fields removed: {sensitivity_line(m['sensitivity_unreliable_fields'])}.", ""]
    rows += ["| topic | reviews | share before | share last 12 mo | z | emerging |", "|---|---|---|---|---|---|"]
    rows += [f"| {t['name']} | {t['n']} | {t['share_before']:.1%} | {t['share_recent']:.1%} | {t['z']} | "
             f"{'yes' if t['emerging'] else ''} |" for t in sorted(m["trends"]["topics"], key=lambda t: -(t["z"] or 0))]
    return "\n".join(rows)


def write(m, path):
    f = facts(m)
    text = llm.ask(PROMPT.format(facts="\n".join(f"{k}: {v}" for k, v in f.items())), system=SYSTEM)
    body, check = render(text, f)
    path.write_text("# Insights report\n\n"
                    "_Prose written by an LLM. Every number was injected from `results/metrics.json`; "
                    f"{check['stray_numbers_replaced']} model-typed numbers were replaced with [?]._\n\n"
                    f"{body.strip()}\n\n## Numbers (generated by code, not the LLM)\n\n{tables(m)}\n")
    return check


# ------------------------------------------------------------------ failure gallery

def _quote(text, n=700):
    text = text if len(text) <= n else text[:n].rsplit(" ", 1)[0] + " …"
    return "\n".join("> " + line for line in text.splitlines() if line.strip())


def _fields(row):
    if not isinstance(row.sentiment, str):
        return "LLM fields: missing (dropped by the extractor)"
    return (f"LLM fields: sentiment={row.sentiment}, effectiveness={row.effectiveness}, severity={row.severity}, "
            f"discontinued={row.discontinued}, side_effects={list(row.side_effects) if row.side_effects is not None else []}")


def failures(df, y, te, p, fields, lab, path, k=3, k_extract=2):
    """Most confident holdout errors of the final full-text model, plus extraction disagreements.

    Disagreements come from hand labels when they exist; otherwise reviews whose LLM sentiment contradicts
    the star rating (positive at rating <= 2, negative at rating >= 9). Returns the number of entries written.
    """
    f = df.merge(fields, on="id", how="left")
    ho = f.iloc[te].assign(p=p, y=y[te])
    picks = [("False positive", "predicted low, rating was high", ho[ho.y == 0].nlargest(k, "p")),
             ("False negative", "predicted fine, rating was low", ho[ho.y == 1].nsmallest(k, "p"))]

    if lab is not None and len(lab):
        hum = lab[[c + "_human" for c in LABEL_FIELDS]].to_numpy()
        mach = lab[[c + "_llm" for c in LABEL_FIELDS]].to_numpy()
        n_dis = ((hum != "") & (mach != "") & (hum != mach)).sum(axis=1)
        dis = lab.assign(n_dis=n_dis)[n_dis > 0].nlargest(k_extract, "n_dis")
        extra = ("Extraction disagreement", "reference label vs LLM", f[f.id.isin(dis.id)], lab.set_index("id"))
    else:
        clash = f[((f.sentiment == "positive") & (f.rating <= 2)) | ((f.sentiment == "negative") & (f.rating >= 9))]
        extra = ("Sentiment vs rating clash", "LLM sentiment contradicts the stars (no hand labels yet)",
                 clash.sample(min(k_extract, len(clash)), random_state=0), None)

    out = ["# Where it breaks: failure gallery", "",
           "Selected by code from `run.py`, not hand-picked: the most confident holdout errors of the final "
           "full-text model, and extraction disagreements. Read each one and fill in the _why_ line.", ""]
    n = 0
    for title, sub, rows in picks:
        for r in rows.itertuples():
            n += 1
            out += [f"### {title}: {r.drugName} ({r.condition}), rating {r.rating:.0f}, P(low) = {r.p:.2f}",
                    f"_{sub}_", "", _quote(r.review), "", _fields(r), "", "_Why:_ (to fill in after reading)", ""]
    title, sub, rows, labels = extra
    for r in rows.itertuples():
        n += 1
        out += [f"### {title}: {r.drugName} ({r.condition}), rating {r.rating:.0f}", f"_{sub}_", "", _quote(r.review), ""]
        if labels is not None:
            h = labels.loc[r.id]
            out += ["| field | reference | LLM |", "|---|---|---|"]
            out += [f"| {c} | {h[c + '_human'] or '—'} | {h[c + '_llm'] or '—'} |" for c in LABEL_FIELDS]
        else:
            out.append(_fields(r))
        out += ["", "_Why:_ (to fill in after reading)", ""]
    path.write_text("\n".join(out))
    return n
