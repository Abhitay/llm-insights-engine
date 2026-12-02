# Reference labels (`labels.csv`)

The four label columns (sentiment, effectiveness, severity, discontinued) were written by **Claude Sonnet**,
acting as a reference annotator through a Claude Code agent. It saw only this file's review text and the
field definitions in `extract.py`, never the pipeline's extractions. **They are not human labels.**

So the kappa in `results/metrics.json` measures agreement between two models (Haiku extracting at scale vs
Sonnet annotating carefully), not model-vs-human accuracy. To turn it into a human check, overwrite these
columns with your own labels and rerun `python run.py`; nothing else changes.
