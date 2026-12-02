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

One full run on the first 2,000 reviews of the 5,000-review working sample (1,600 train / 400 holdout, 106 holdout positives, base rate 26.6%; reviews 2008-02-25 to 2017-12-10). Every number is copied from `results/metrics.json` by script. AUC intervals are holdout bootstraps; Δ is a paired bootstrap, and P>0 is the share of resamples where the rung helped.

**full_text** (kept proposed features: `prop:review_word_count`, `prop:length_vs_drug_mean`, `prop:switching_mentions`)

| rung | holdout AUC [95% CI] | Δ AUC vs previous (P>0) | holdout PR-AUC [95% CI] | verdict | est. tokens per +0.01 AUC |
|---|---|---|---|---|---|
| tabular (condition, drug, year, month) | 0.679 [0.615, 0.734] |  | 0.466 [0.379, 0.559] |  |  |
| + TF-IDF (1-2 grams, 3K terms) | 0.802 [0.747, 0.853] | +0.123 (P>0 = 1.00) | 0.649 [0.554, 0.742] | lift |  |
| + embeddings (bge-small, PCA 64) | 0.902 [0.869, 0.932] | +0.099 (P>0 = 1.00) | 0.787 [0.716, 0.852] | lift | 21,855 |
| + LLM-extracted fields | 0.961 [0.944, 0.976] | +0.059 (P>0 = 1.00) | 0.896 [0.845, 0.940] | lift | 56,395 |
| + LLM-proposed features | 0.962 [0.947, 0.977] | +0.001 (P>0 = 0.71) | 0.901 [0.851, 0.942] | no detectable lift | 22,850 |

**first_25_words** (kept proposed features: none)

| rung | holdout AUC [95% CI] | Δ AUC vs previous (P>0) | holdout PR-AUC [95% CI] | verdict | est. tokens per +0.01 AUC |
|---|---|---|---|---|---|
| tabular (condition, drug, year, month) | 0.679 [0.615, 0.734] |  | 0.466 [0.379, 0.559] |  |  |
| + TF-IDF (1-2 grams, 3K terms) | 0.745 [0.690, 0.799] | +0.065 (P>0 = 1.00) | 0.535 [0.441, 0.629] | lift |  |
| + embeddings (bge-small, PCA 64) | 0.846 [0.803, 0.892] | +0.101 (P>0 = 1.00) | 0.700 [0.614, 0.779] | lift | 6,114 |
| + LLM-extracted fields | 0.892 [0.853, 0.927] | +0.046 (P>0 = 1.00) | 0.782 [0.706, 0.853] | lift | 32,843 |
| + LLM-proposed features | 0.892 [0.853, 0.927] | +0.000 (P>0 = 0.00) | 0.782 [0.706, 0.853] | no detectable lift | – |

**Do LLM-extracted fields add anything over TF-IDF + embeddings?** Yes, in both framings. On full text they add +0.059 AUC (+0.037 to +0.087); on the first 25 words, where the verdict is usually not stated yet, they still add +0.046 (+0.015 to +0.073). They are also the most expensive gain per AUC point. The LLM-proposed features do not earn their place: +0.001 on full text (P>0 = 0.71), and none were kept on the first 25 words.

**Extraction reliability** (full text, 60 reference-labeled rows from `data/labels.csv`; the reference is a second model, not a person; see Caveats)

| field | n | kappa [95% CI] | raw agreement | reliable (≥ 0.6) |
|---|---|---|---|---|
| sentiment | 60 | 0.89 [0.76, 0.97] | 93% | yes |
| effectiveness | 60 | 0.82 [0.70, 0.94] | 88% | yes |
| severity | 60 | 0.81 [0.69, 0.93] | 87% | yes |
| discontinued | 60 | 0.95 [0.84, 1.00] | 98% | yes |

Sensitivity run without unreliable fields: skipped, no field fell below kappa 0.6.
Emerging topics (last 12 months, 397 reviews, vs the 1,603 before; z ≥ 2): **Monistat yeast infection burning** (4.7% → 8.3%, z = 2.87); **Gastrointestinal and systemic side effects** (6.6% → 10.6%, z = 2.7). With 12 topics tested, about one false flag in four runs is expected by chance.

**How this run was produced.** No API key was used. Every `complete` call was answered by Claude running as Claude Code agents through the record-and-replay bridge in `bridge.py`: Claude Haiku for the batched field extraction (140 calls of 20 or 50 reviews), Claude Sonnet for the dataset profile, the 12 topic names and the report (14 calls). Each answer is stored with its model in `.bridge/answers/`; an extraction answer that skipped any review id was rejected and re-asked, so no rows are missing. Embeddings are `BAAI/bge-small-en-v1.5`, run locally. `python run.py --n 2000` replays the stored answers and reproduces these numbers.

## Where it breaks

From [`results/failures.md`](results/failures.md), which code picks (the most confident holdout misses of
the final full-text model, plus extraction disagreements), not a hand-picked set:
- **False positives are mid ratings with negative text.** All three are rated 5 or 6, just above the
  `rating <= 4` cut, and read negative (one sentiment=negative, effectiveness=none). The model is
  confident (P = 0.97 to 0.98) because the LLM fields say "unhappy"; the threshold, not the text, makes them
  positives.
- **False negatives are "it worked, but".** Rated 1 to 3, the reviews say the drug worked
  (effectiveness=full or partial, sentiment=mixed) and then describe side effects or stopping. The model
  leans on sentiment and effectiveness, so a low rating driven by side effects slips through (P = 0.02 to 0.03).
- **Extraction disagreements are on adjacent levels.** Both gallery cases match on sentiment and
  discontinued and differ one step on the ordinal fields (severity moderate vs severe; effectiveness none
  vs unclear, partial vs full). Kappa treats these as full misses; a weighted kappa would be kinder.

## How `llm.py` is wired

`complete` is a record-and-replay bridge, so the project runs without an API key:

```bash
python run.py --n 2000                           # replays stored answers; unanswered requests go to .bridge/pending/
python bridge.py status                          # what is pending, grouped by prompt
python bridge.py batch --model haiku --size 12   # pending requests -> .bridge/batches/*.json
# an LLM answers each batch file into <batch>.out.json (here: Claude Code agents, one per batch)
python bridge.py ingest                          # checks each answer against its schema, and that no review id was dropped
python run.py --n 2000                           # repeat until nothing is pending
```

A run takes two rounds: profile, extraction and topic names first, then the report. `embed` runs
`BAAI/bge-small-en-v1.5` locally. To use a paid API instead, replace the body of `complete` with a real call
(for example the Anthropic SDK's `messages.parse` with `output_format=schema`); nothing else changes.
`ask()` adds a disk cache and one retry on top, so a rerun resumes where it stopped.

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
- **Small sample.** This run uses 2,000 of the 5,000 sampled reviews, to keep the agent-answered extraction affordable: 400 holdout rows with 106 positives. The CIs show it. They cover holdout sampling
  only, not variation from refitting the model or re-running the LLM.
- **Kappa covers full-text extraction only.** The first-25-words fields are not hand-validated.
- **Feature selection is optimistic on CV.** Proposed features are kept on any positive CV lift, so the
  `llm_proposed` CV score is biased upward. The holdout is never used to choose, so trust the holdout column.
- **`usefulCount` is excluded.** Helpful votes pile up after a review is posted (and track the rating), so
  using it would leak the answer for a predict-at-posting framing.
- **Random split, not temporal.** Reviews from the same drug and year sit on both sides of the split.
- **Emerging topics are 12 z-tests.** At z ≥ 2 roughly one false flag in four runs is expected by chance;
  topic share is also sensitive to k and to the 2015+ volume jump in the data.
- **The kappa reference is a model, not a person.** The 60 reference labels were written by Claude Sonnet as a careful annotator (see `data/LABELS.md`), and the extractions by Claude Haiku, so the kappa table measures agreement between two models, which can share blind spots. Overwrite the label columns with your own and rerun for a human check.
- **The model answers came from Claude agents, not an API.** Same prompts and schemas an API call would get, but no sampling temperature and no billed usage, so token counts and tokens per AUC point are chars/4 estimates.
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
