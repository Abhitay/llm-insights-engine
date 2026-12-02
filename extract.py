"""Stage 1 (profile) and stage 2 (per-review field extraction + Cohen's kappa vs hand labels)."""
import json
from typing import Literal

import numpy as np
import pandas as pd
from pydantic import BaseModel
from sklearn.metrics import cohen_kappa_score

import llm

FEATURE_COLUMNS = ["drugName", "condition", "review", "date"]  # what LLM-written feature code may see


# ------------------------------------------------------------------ stage 1: profile

class Hypothesis(BaseModel):
    statement: str
    how_to_test: str


class FeatureIdea(BaseModel):
    name: str
    rationale: str
    code: str


class Profile(BaseModel):
    hypotheses: list[Hypothesis]
    features: list[FeatureIdea]


PROFILE_SYSTEM = "You are a senior data scientist doing a first pass over a new dataset. Be concrete and testable."

PROFILE_PROMPT = """Dataset: patient drug reviews from Drugs.com.
Target: low_rating = 1 if rating <= 4 (on a 1-10 scale) else 0. We predict it from the columns below.

Schema:
{schema}

Sample rows (reviews truncated):
{rows}

Return:
1. Up to 6 hypotheses about what drives low ratings or how reviews change over time, each with how to test it.
2. Up to 8 candidate features, each as Python source for exactly one function:

    def feature(df):
        return <pandas Series, one numeric value per row, same index as df>

The function receives a DataFrame with ONLY these columns: {cols} (date is datetime64).
Rules: no imports (pd, np and re are already defined), no file/network access, no dunder attributes,
must run in under 10 seconds on 5,000 rows. Do not use the rating; it is not passed in.
Prefer features a bag-of-words model would miss (structure, timing, drug/condition-level context)."""


def profile(df):
    schema = "\n".join(
        f"- {c}: {df[c].dtype}, {df[c].isna().mean():.1%} null, {df[c].nunique()} unique"
        for c in df.columns)
    rows = df.sample(min(15, len(df)), random_state=0).assign(review=lambda d: d.review.str[:300])
    prompt = PROFILE_PROMPT.format(schema=schema, rows=rows.to_csv(index=False), cols=", ".join(FEATURE_COLUMNS))
    return llm.ask(prompt, system=PROFILE_SYSTEM, schema=Profile)


# ------------------------------------------------------------------ stage 2: extract

class ReviewFields(BaseModel):
    id: int
    sentiment: Literal["negative", "mixed", "positive"]
    effectiveness: Literal["none", "partial", "full", "unclear"]
    side_effects: list[str]
    severity: Literal["none", "mild", "moderate", "severe"]
    discontinued: bool


class ExtractBatch(BaseModel):
    reviews: list[ReviewFields]


LABEL_FIELDS = ["sentiment", "effectiveness", "severity", "discontinued"]
BATCH = 20
MAX_CHARS = 2000  # 99.9% of reviews are shorter; the rest are cut, not dropped

EXTRACT_SYSTEM = "You extract structured fields from patient drug reviews. Use only what the text says."

EXTRACT_PROMPT = """For each review below return one record with the same id.
- sentiment: the reviewer's overall feeling about the drug (negative / mixed / positive)
- effectiveness: did it work for the condition? none / partial / full / unclear (unclear if not stated)
- side_effects: side effects the reviewer says THEY had, short lowercase names ("nausea", "weight gain"); [] if none
- severity: worst side effect severity: none / mild / moderate / severe
- discontinued: true if the reviewer stopped or plans to stop the drug

{reviews}"""


def extract(df, batch=BATCH):
    """One row per review id with the LLM fields; ids the LLM dropped come back as NaN."""
    records = []
    for i in range(0, len(df), batch):
        part = df.iloc[i:i + batch]
        text = "\n\n".join(f"[id={r.id}] {r.review[:MAX_CHARS]}" for r in part.itertuples())
        try:
            out = llm.ask(EXTRACT_PROMPT.format(reviews=text), system=EXTRACT_SYSTEM, schema=ExtractBatch)
        except llm.Pending:  # answered by the next bridge round (see bridge.py)
            continue
        wanted = set(part.id)
        records += [r.model_dump() for r in out.reviews if r.id in wanted]
    fields = pd.DataFrame(records, columns=list(ReviewFields.model_fields)).drop_duplicates("id")
    return df[["id"]].merge(fields, on="id", how="left")


KAPPA_RELIABLE = 0.6
KAPPA_MIN_N = 10  # kappa on fewer rows is noise


def labeled(fields, labels_path):
    """Hand labels joined to LLM fields: columns <field>_human / <field>_llm, lowercased strings, '' if blank."""
    if not labels_path.exists():
        return None
    labels = pd.read_csv(labels_path, dtype=str, keep_default_na=False)
    m = labels[["id"] + LABEL_FIELDS].assign(id=labels.id.astype(int)).merge(fields, on="id", suffixes=("_human", "_llm"))
    for f in LABEL_FIELDS:
        m[f + "_human"] = m[f + "_human"].str.strip().str.lower()
        m[f + "_llm"] = m[f + "_llm"].map(lambda v: "" if pd.isna(v) else str(v).lower())
    return m


def kappa(fields, labels_path, boot=1000):
    """Cohen's kappa (unweighted) per field with n and a bootstrap 95% CI. Blank label cells are skipped.

    A field with kappa < KAPPA_RELIABLE is flagged unreliable; run.py re-scores the ladder without it.
    """
    m = labeled(fields, labels_path)
    out = {"n_labeled": 0, "unreliable": []}
    if m is None:
        return out
    rng = np.random.default_rng(0)
    for f in LABEL_FIELDS:
        ok = (m[f + "_human"] != "") & (m[f + "_llm"] != "")
        h, l = m.loc[ok, f + "_human"].to_numpy(), m.loc[ok, f + "_llm"].to_numpy()
        out["n_labeled"] = max(out["n_labeled"], len(h))
        if len(h) < KAPPA_MIN_N:
            continue
        k = float(cohen_kappa_score(h, l))
        bs = []
        for _ in range(boot):
            i = rng.integers(0, len(h), len(h))
            if len(set(h[i]) | set(l[i])) > 1:
                bs.append(cohen_kappa_score(h[i], l[i]))
        bs = np.array(bs)[~np.isnan(bs)]
        ci = [round(float(v), 3) for v in np.percentile(bs, [2.5, 97.5])] if len(bs) else None
        out[f] = {"kappa": round(k, 3), "ci": ci,
                  "agreement": round(float((h == l).mean()), 3), "n": len(h),
                  "reliable": bool(k >= KAPPA_RELIABLE)}
        if k < KAPPA_RELIABLE:
            out["unreliable"].append(f)
    return out


def save(obj, path):
    path.write_text(json.dumps(obj.model_dump() if hasattr(obj, "model_dump") else obj, indent=2, default=str))
