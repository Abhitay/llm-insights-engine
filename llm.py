"""The only file that talks to an LLM.

How it is wired (no API key, no fine-tuning anywhere):
  complete  record-and-replay through bridge.py. Answers come from Claude Sonnet / Haiku running as Claude
            Code agents; each answer is stored with the model that wrote it in .bridge/answers/. A request
            with no stored answer is written to .bridge/pending/ and raises Pending.
  embed     BAAI/bge-small-en-v1.5 (sentence-transformers, runs locally, off the shelf).
To use a paid API instead, replace `complete`/`embed` with real calls; nothing else changes.
Everything else in the repo calls `ask` / `embed_all`, which add a disk cache, one retry, and
call/token counting on top of these two functions.
"""
import hashlib
import json
from pathlib import Path

import numpy as np

from bridge import ANSWERS, PENDING

EMBED_MODEL = "BAAI/bge-small-en-v1.5"
COMPLETE_MODEL = "Claude Sonnet / Haiku via Claude Code agents (record-and-replay; see bridge.py)"

# Fill these in for your model to get dollar estimates in metrics.json (USD per 1M tokens).
PRICE_IN_PER_MTOK = None
PRICE_OUT_PER_MTOK = None
PRICE_EMBED_PER_MTOK = None

MISSES = set()  # requests this run needed but found no stored answer for


class Pending(Exception):
    """No stored answer for this request yet; it has been written to .bridge/pending/."""


def complete(prompt, system=None, schema=None):
    """Return text, or a validated instance of `schema` (a Pydantic model class) when given."""
    req = {"system": system, "prompt": prompt, "schema": schema.model_json_schema() if schema else None}
    key = hashlib.sha256(json.dumps(req, sort_keys=True).encode()).hexdigest()[:24]
    f = ANSWERS / f"{key}.json"
    if not f.exists():
        PENDING.mkdir(parents=True, exist_ok=True)
        p = PENDING / f"{key}.json"
        if not p.exists():
            p.write_text(json.dumps({"key": key, **req}))
        MISSES.add(key)
        raise Pending(key)
    out = json.loads(f.read_text())["output"]
    if schema is None:
        return out
    return schema.model_validate_json(out) if isinstance(out, str) else schema.model_validate(out)


_embedder = []


def embed(texts):
    """Return one vector (list[float]) per input text."""
    if not _embedder:
        from sentence_transformers import SentenceTransformer
        _embedder.append(SentenceTransformer(EMBED_MODEL))
    return _embedder[0].encode(list(texts), normalize_embeddings=True, batch_size=32).tolist()


# ---------------------------------------------------------------- plumbing below, no need to touch

CACHE_DIR = Path(".cache")
EMBED_BATCH = 100
usage = {}


def reset_usage():
    usage.clear()
    usage.update(complete_calls=0, embed_calls=0, cache_hits=0,
                 est_in_tokens=0, est_out_tokens=0, est_embed_tokens=0)


reset_usage()


def _tok(s):
    return len(s) // 4  # ponytail: chars/4 estimate; read your provider's usage fields for exact counts


def _key(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True, default=str).encode()).hexdigest()[:32]


def ask(prompt, system=None, schema=None):
    """Cached, counted `complete`. Same return type as `complete`.

    Token estimates are counted on cache hits too, so est_* always describe the full pipeline's cost
    (what a cold run would pay); complete_calls counts only calls actually sent this run.
    """
    f = CACHE_DIR / "complete" / f"{_key(prompt, system, schema and schema.model_json_schema())}.json"
    if f.exists():
        usage["cache_hits"] += 1
        raw = json.loads(f.read_text())
    else:
        for attempt in range(2):  # one retry: a bad JSON reply from 1 of ~365 calls should not kill the run
            try:
                out = complete(prompt, system=system, schema=schema)
                break
            except Pending:
                raise
            except Exception:
                if attempt:
                    raise
        raw = out.model_dump() if schema else out
        usage["complete_calls"] += 1
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps(raw))
    usage["est_in_tokens"] += _tok(prompt + (system or "") + (json.dumps(schema.model_json_schema()) if schema else ""))
    usage["est_out_tokens"] += _tok(json.dumps(raw))
    return schema.model_validate(raw) if schema else raw


def embed_all(texts):
    """Cached, batched, counted `embed`. Returns an (n, d) float32 array."""
    out = []
    for i in range(0, len(texts), EMBED_BATCH):
        batch = list(texts[i:i + EMBED_BATCH])
        usage["est_embed_tokens"] += sum(_tok(t) for t in batch)
        f = CACHE_DIR / "embed" / f"{_key(batch)}.npy"
        if f.exists():
            usage["cache_hits"] += 1
            out.append(np.load(f))
            continue
        vecs = np.asarray(embed(batch), dtype=np.float32)
        assert vecs.shape[0] == len(batch), "embed() must return one vector per text"
        usage["embed_calls"] += 1
        f.parent.mkdir(parents=True, exist_ok=True)
        np.save(f, vecs)
        out.append(vecs)
    return np.vstack(out)


def tokens_since(before):
    """Estimated tokens used since a `dict(usage)` snapshot, plus USD if prices are set."""
    d = {k: usage[k] - before[k] for k in ("est_in_tokens", "est_out_tokens", "est_embed_tokens")}
    d["est_tokens"] = sum(d.values())
    d["est_usd"] = usd(d["est_in_tokens"], d["est_out_tokens"], d["est_embed_tokens"])
    return d


def usd(in_tok, out_tok, embed_tok):
    """Estimated USD for these token counts. None until the PRICE_* constants are set."""
    if None in (PRICE_IN_PER_MTOK, PRICE_OUT_PER_MTOK, PRICE_EMBED_PER_MTOK):
        return None
    return round((in_tok * PRICE_IN_PER_MTOK + out_tok * PRICE_OUT_PER_MTOK + embed_tok * PRICE_EMBED_PER_MTOK) / 1e6, 4)
