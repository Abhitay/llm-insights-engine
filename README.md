# llm-insights-engine

An LLM as the analyst's helper, measured by real model lift.

Given a table with free text, categories and dates, an LLM proposes hypotheses and features, pulls
structured fields out of the text, and names the topics that are growing. A plain XGBoost feature ladder
then shows which of those LLM contributions actually improve a model, on fixed folds and a fixed holdout,
with bootstrap confidence intervals on every number. "The LLM adds nothing measurable here" is a
result this repo is built to report, not hide. No model weights are changed anywhere: every LLM call is a
prompt through `llm.py`.

**Data:** 5,000 Drugs.com patient reviews from the UCI Drug Review dataset ([data/SOURCES.md](data/SOURCES.md)).
**Target:** `low_rating = rating <= 4` (25.1% of the sample), predicted from drug, condition, date and review text.

## Two framings, because the target lives in the text

A low rating is usually *said* in the review ("worst drug ever"), so on full text any text model is near
its ceiling and every later rung has little room to add. The ladder therefore runs twice on the same
rows, folds and holdout:

- **full_text**: the whole review.
- **first_25_words**: only the opening 25 words, where reviewers mostly describe their situation and the
  verdict often has not appeared yet. Text helps less here, so it is the fairer test of whether
  LLM-extracted fields carry signal that bag-of-words misses.

## Pipeline (`python run.py`)

| stage | what happens | LLM calls (default sample) |
|---|---|---|
| 1. Profile | LLM reads the schema + 15 rows, writes hypotheses and up to 8 candidate features as small pandas functions → `results/profile.json` | 1 |
| 2. Extract | Each review → `sentiment`, `effectiveness`, `side_effects[]`, `severity`, `discontinued`, schema-validated with Pydantic. Full text: 20 reviews per call; first 25 words: 50 per call. Full-text fields are checked against hand labels: Cohen's kappa per field with n and a bootstrap 95% CI | 250 + 100 |
| 3. Trends | Embed reviews (both framings) → k-means (k=12) on full text → LLM names each cluster from its central reviews and distinctive terms → quarterly topic share → two-proportion z-test, last 12 months vs before; z ≥ 2 = emerging | 100 embed + 12 |
| 4. Feature ladder | Same XGBoost, same 5 CV folds, same 20% holdout, per framing. Rungs add up: tabular → +TF-IDF → +embeddings → +LLM fields → +LLM-proposed features. Proposed features run sandboxed-ish and are kept only if they raise mean CV AUC. Every rung gets bootstrap 95% CIs (1,000 resamples) on holdout AUC and PR-AUC, a paired bootstrap of its change vs the rung before, a verdict, and its LLM cost per +0.01 AUC. Fields with kappa < 0.6 are dropped in a sensitivity re-run. SHAP, calibration curve and a failure gallery on the final full-text model | 0 |
| 5. Report | LLM writes the insights prose using `{{placeholders}}` only; numbers are injected from `metrics.json`, and any digit the model types itself is replaced with `[?]` | 1 |

**Total for the default 5,000 rows: 364 `complete` calls + 100 `embed` calls (100 texts each).**
Estimated volume (chars/4, from a dry run): ~0.88M input tokens, ~0.33M output tokens (plus any
thinking tokens your model bills), ~0.71M embedding tokens. Set the `PRICE_*` constants in `llm.py` to
get dollar figures in `metrics.json`. Every call is cached under `results/cache/`, so a rerun after a
crash, or to regenerate figures, costs nothing. `python run.py --n 500` is a cheap first try
(49 + 10 calls).

Outputs in `results/`: `metrics.json` (every headline number), `report.md`, `failures.md`,
`profile.json`, `llm_fields_{full_text,first_25_words}.csv`,
`figures/{ladder,topic_share,shap,calibration}.png`.

## How to read the numbers

- `0.871 [0.85, 0.89]` = holdout AUC with its bootstrap 95% CI.
- `+0.006 (P>0 = 0.78)` = change vs the rung before, on the same bootstrap resamples (paired), and the
  share of resamples in which the change was above zero.
- **Verdict:** `lift` only when the 95% CI of the paired change excludes zero; `loss` when it is entirely
  below zero; otherwise `no detectable lift`. With ~250 positives in the holdout, changes under about
  0.01 AUC will usually land in `no detectable lift`, and that is the honest reading.
- **Cost per point** = estimated LLM tokens (and USD once prices are set) behind a rung, divided by its
  AUC gain in units of 0.01. Embeddings are charged their embed tokens, LLM fields their extraction
  tokens, LLM-proposed features the profile call. `n/a` = the rung gained nothing.

## Results

_Placeholders until the first real run. Every number here will be copied from `results/metrics.json`._

**full_text** (kept proposed features: —)

| rung | holdout AUC [95% CI] | Δ AUC vs previous (P>0) | holdout PR-AUC [95% CI] | verdict | tokens per +0.01 AUC |
|---|---|---|---|---|---|
| tabular (condition, drug, year, month) | — [—, —] | | — [—, —] | | |
| + TF-IDF (1-2 grams, 3K terms) | — [—, —] | — (P>0 = —) | — [—, —] | — | |
| + embeddings (PCA 64) | — [—, —] | — (P>0 = —) | — [—, —] | — | — |
| + LLM-extracted fields | — [—, —] | — (P>0 = —) | — [—, —] | — | — |
| + LLM-proposed features | — [—, —] | — (P>0 = —) | — [—, —] | — | — |

**first_25_words** (kept proposed features: —)

| rung | holdout AUC [95% CI] | Δ AUC vs previous (P>0) | holdout PR-AUC [95% CI] | verdict | tokens per +0.01 AUC |
|---|---|---|---|---|---|
| tabular | — [—, —] | | — [—, —] | | |
| + TF-IDF | — [—, —] | — (P>0 = —) | — [—, —] | — | |
| + embeddings | — [—, —] | — (P>0 = —) | — [—, —] | — | — |
| + LLM-extracted fields | — [—, —] | — (P>0 = —) | — [—, —] | — | — |
| + LLM-proposed features | — [—, —] | — (P>0 = —) | — [—, —] | — | — |

**Do LLM-extracted fields add anything over TF-IDF + embeddings?** — _(one plain sentence per
framing, from the verdict column. If the verdict is `no detectable lift`, the sentence says that.)_

**Extraction reliability** (full text, hand-labeled rows from `data/labels.csv`)

| field | n | kappa [95% CI] | reliable (≥ 0.6) |
|---|---|---|---|
| sentiment | — | — [—, —] | — |
| effectiveness | — | — [—, —] | — |
| severity | — | — [—, —] | — |
| discontinued | — | — [—, —] | — |

Sensitivity, unreliable fields removed from the ladder: —.
Emerging topics: —.

## Where it breaks

_To write after the first real run, from `results/failures.md`._ That file is generated by code, not
hand-picked: the three most confident false positives and false negatives of the final full-text model
on the holdout, plus two extraction failures (hand-label disagreements, or before labeling, reviews whose
LLM sentiment contradicts the star rating). Each entry has the review, the model's probability, the LLM
fields, and a blank _why_ line to fill in after reading. Summarize the recurring patterns here, with
counts from the gallery, not guesses.

## Wiring `llm.py`

Replace the two stubs at the top of `llm.py`; nothing else changes. Example with the Anthropic SDK
(`pip install anthropic`, key in `ANTHROPIC_API_KEY`):

```python
import anthropic

client = anthropic.Anthropic()
MODEL = "claude-opus-5-5"  # your call; the 350 extraction calls dominate cost


def complete(prompt, system=None, schema=None):
    kw = dict(model=MODEL, max_tokens=16000, messages=[{"role": "user", "content": prompt}])
    if system:
        kw["system"] = system
    if schema:
        r = client.messages.parse(**kw, output_format=schema)  # validated Pydantic object
        if r.stop_reason == "refusal":
            raise RuntimeError("model refused")
        return r.parsed_output
    r = client.messages.create(**kw)
    return "".join(b.text for b in r.content if b.type == "text")
```

Embeddings come from a separate provider: any function that returns one vector per text works, e.g.
a local model (`SentenceTransformer("all-MiniLM-L6-v2").encode(texts).tolist()`) or a hosted
embeddings API. `ask()` retries a failed `complete` once; a second failure stops the run, and the
cache means a rerun resumes where it stopped.

## Tests

```bash
python test_smoke.py
```

Runs the whole pipeline twice on 300 real rows with deterministic fake `complete`/`embed` (no API,
~30 s) and checks: both framings score all five rungs with valid CIs, paired deltas and verdicts; unsafe
feature code is rejected (imports, dunders, file writes, constant output, timeouts); a dropped extraction
row is handled; model-typed numbers are stripped from the report; the failure gallery has 5-8 entries;
call counts match the formula above; the rerun hits the cache; kappa gets per-field n and CI, flags a
field below 0.6, and the sensitivity run drops it.

## Caveats

- **The target lives in the text.** The extracted `sentiment` field is close to the target by
  construction, so on full text the ladder answers only the marginal question: anything over TF-IDF +
  embeddings? The first-25-words framing is the harder test, but it is still the same reviews and target.
- **Small sample.** 1,000 holdout rows with ~250 positives; the CIs show it. They cover holdout sampling
  only, not variation from refitting the model or re-running the LLM.
- **Kappa covers full-text extraction only.** The first-25-words fields are not hand-validated.
- **Feature selection is optimistic on CV.** Proposed features are kept on any positive CV lift, so the
  `llm_proposed` CV score is biased upward. The holdout is never used to choose, so trust the holdout column.
- **`usefulCount` is excluded.** Helpful votes pile up after a review is posted (and track the rating), so
  using it would leak the answer for a predict-at-posting framing.
- **Random split, not temporal.** Reviews from the same drug and year sit on both sides of the split.
- **Emerging topics are 12 z-tests.** At z ≥ 2 roughly one false flag in four runs is expected by chance;
  topic share is also sensitive to k and to the 2015+ volume jump in the data.
- **Kappa needs a human.** `data/labels.csv` ships with 60 reviews and blank label columns; until they are
  filled, `metrics.json` reports `n_labeled: 0` and the sensitivity run is skipped. 60 rows give wide
  kappa CIs; the table shows how wide.
- **The sandbox is not a security boundary.** LLM-written feature code is AST-filtered, gets stripped
  builtins and a 10 s timeout. That stops accidents, not an attacker. Run it on your own machine.
- **Token counts are estimates** (chars/4). Use your provider's usage fields for exact cost.

## Files

```
llm.py          the only file that calls an LLM: complete(), embed() stubs + cache/retry/usage
data.py         download + checksum + clean + fixed 5K sample
extract.py      stage 1 profile, stage 2 field extraction, Cohen's kappa
trends.py       stage 3 topics, naming, emerging-topic test, figure
ladder.py       stage 4 feature blocks, sandbox for LLM feature code, scoring, bootstrap CIs, SHAP, calibration
report.py       stage 5 LLM prose with injected numbers, failure gallery
run.py          runs all five stages, writes results/
test_smoke.py   end-to-end test with fake LLM functions
data/           sample.csv, labels.csv, SOURCES.md
```
