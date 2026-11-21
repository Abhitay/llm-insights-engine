# Data sources

## UCI Drug Review Dataset (Drugs.com)

- What: 215,063 patient reviews scraped from Drugs.com: `drugName`, `condition`, `review`, `rating` (1-10), `date` (2008-02 to 2017-12), `usefulCount`.
- Page: https://archive.ics.uci.edu/dataset/462/drug+review+dataset+drugs+com (DOI 10.24432/C5SK5S)
- File used: https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip
  (the newer `static/public/462/...zip` link returned 404 on 2026-11-21; the legacy path above works)
- sha256 of the zip: `71cf6adb29fe9dd61ae77bed2f5674db623959de38e2f0a51f74f6e91312e519` (checked by `data.py`)
- License: UCI publishes its datasets under CC BY 4.0. The dataset page renders by JavaScript, so this was not confirmed from the page itself; check it before redistributing.
- Cite: Gräßer, Kallumadi, Malberg, Zaunseder. *Aspect-Based Sentiment Analysis of Drug Reviews Applying Cross-Domain and Cross-Data Learning.* Digital Health 2018.

## Files here

| file | what | in git |
|---|---|---|
| `raw/drugsCom_raw.zip` | the original download (43 MB) | no, `python data.py` fetches it |
| `sample.csv` | the fixed working sample, 5,000 rows | yes |
| `labels.csv` | 60 sample reviews for hand labeling (blank until labeled) | yes |

## How `sample.csv` is made (`data.py`)

1. Concatenate the train and test TSVs (they are one random split of the same scrape).
2. HTML-unescape review text (`&#039;` -> `'`), strip the wrapping quotes.
3. Set 1,171 scraped-junk conditions (`"<n></span> users found this comment helpful."`) to missing.
4. Drop duplicate review texts (only 128K of 215K reviews are unique: the same review appears under brand and generic drug names). Without this, copies of one review can land on both sides of the train/holdout split.
5. Random sample of 5,000 with `random_state=42`. 25.1% of the sample has rating <= 4.

## Labeling `labels.csv`

Fill the four blank columns from the review text alone (rating is deliberately left out of the file):

| column | allowed values |
|---|---|
| `sentiment` | negative, mixed, positive |
| `effectiveness` | none, partial, full, unclear |
| `severity` | none, mild, moderate, severe (worst side effect the reviewer had) |
| `discontinued` | true, false (stopped or plans to stop the drug) |

Blank cells are skipped. Kappa is reported per field once at least 10 rows of that field are labeled.
