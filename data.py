"""Download the UCI Drug Review dataset once and cut the fixed working sample (data/sample.csv)."""
import hashlib
import html
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

RAW_URL = "https://archive.ics.uci.edu/ml/machine-learning-databases/00462/drugsCom_raw.zip"
RAW_SHA256 = "71cf6adb29fe9dd61ae77bed2f5674db623959de38e2f0a51f74f6e91312e519"
DATA = Path(__file__).parent / "data"
RAW_ZIP = DATA / "raw" / "drugsCom_raw.zip"
SAMPLE = DATA / "sample.csv"
N_SAMPLE = 5000
SEED = 42


def _download():
    RAW_ZIP.parent.mkdir(parents=True, exist_ok=True)
    if not RAW_ZIP.exists():
        urllib.request.urlretrieve(RAW_URL, RAW_ZIP)
    digest = hashlib.sha256(RAW_ZIP.read_bytes()).hexdigest()
    if digest != RAW_SHA256:
        raise RuntimeError(f"{RAW_ZIP} sha256 {digest} != expected {RAW_SHA256}; delete it and retry")


def build_sample():
    _download()
    with zipfile.ZipFile(RAW_ZIP) as z:
        df = pd.concat([pd.read_csv(z.open(n), sep="\t") for n in ("drugsComTrain_raw.tsv", "drugsComTest_raw.tsv")])
    df = df.rename(columns={"Unnamed: 0": "id"})
    df["review"] = df["review"].map(html.unescape).str.strip().str.strip('"').str.strip()
    # Scraping artifact: ~1K rows have "<n></span> users found this comment helpful." as the condition.
    df.loc[df["condition"].str.contains("</span>", na=False), "condition"] = None
    df["date"] = pd.to_datetime(df["date"], format="%B %d, %Y")
    # Same review text is often posted under brand + generic names; dedupe so it cannot sit in train and holdout.
    df = df.drop_duplicates("review")
    df = df.sample(N_SAMPLE, random_state=SEED).sort_values("id")
    df[["id", "drugName", "condition", "review", "rating", "date", "usefulCount"]].to_csv(SAMPLE, index=False)
    return len(df)


def load(n=None):
    """The working sample; `n` takes the first n rows (by id) for cheap dry runs."""
    if not SAMPLE.exists():
        build_sample()
    df = pd.read_csv(SAMPLE, parse_dates=["date"])
    return df.head(n).reset_index(drop=True) if n else df


if __name__ == "__main__":
    print(build_sample(), "rows ->", SAMPLE)
