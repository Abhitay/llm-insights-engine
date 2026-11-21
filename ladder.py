"""Stage 4: the feature ladder. Same XGBoost, same CV folds, same holdout; each rung adds one feature block.

All transforms (top categories, TF-IDF vocabulary, PCA) are fit on the train split only.
CV (5-fold, inside train) is used for every decision; the 20% holdout is only scored, never used to choose.
"""
import ast
import builtins
import re
import signal

import numpy as np
import pandas as pd
import shap
from matplotlib import pyplot as plt
from sklearn.calibration import calibration_curve
from sklearn.decomposition import PCA
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from xgboost import XGBClassifier

from extract import FEATURE_COLUMNS

SEED = 42
XGB = dict(n_estimators=300, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
           tree_method="hist", eval_metric="logloss", random_state=SEED, n_jobs=-1)


def split(y):
    """Fixed 80/20 stratified split + 5 fixed CV folds (as positions into the train index)."""
    idx = np.arange(len(y))
    tr, te = train_test_split(idx, test_size=0.2, stratify=y, random_state=SEED)
    folds = list(StratifiedKFold(5, shuffle=True, random_state=SEED).split(tr, y[tr]))
    return tr, te, folds


# ------------------------------------------------------------------ feature blocks: (matrix, names)

def tabular(df, tr):
    cond = df.condition.fillna("unknown")
    top_c = cond.iloc[tr].value_counts().index[:30]
    top_d = df.drugName.iloc[tr].value_counts().index[:50]
    cols = {f"cond={c}": cond == c for c in top_c} | {f"drug={d}": df.drugName == d for d in top_d}
    cols |= {"year": df.date.dt.year, "month": df.date.dt.month}
    X = pd.DataFrame(cols).astype(float)
    return X.to_numpy(np.float32), [f"tab:{c}" for c in X.columns]


def tfidf(df, tr):
    v = TfidfVectorizer(ngram_range=(1, 2), min_df=3, max_features=3000, sublinear_tf=True, stop_words="english")
    v.fit(df.review.iloc[tr])
    return v.transform(df.review).toarray().astype(np.float32), [f"tfidf:{w}" for w in v.get_feature_names_out()]


def embeddings(emb, tr, dims=64):
    p = PCA(min(dims, len(tr) - 1, emb.shape[1]), random_state=SEED).fit(emb[tr])
    return p.transform(emb).astype(np.float32), [f"emb:pc{i}" for i in range(p.n_components_)]


ORD = {"sentiment": ["negative", "mixed", "positive"], "effectiveness": ["none", "partial", "full"],
       "severity": ["none", "mild", "moderate", "severe"]}


def llm_fields(fields, tr, top_side_effects=15):
    X = pd.DataFrame({f: fields[f].map({v: i for i, v in enumerate(vals)}) for f, vals in ORD.items()})
    X["effectiveness_unclear"] = (fields.effectiveness == "unclear").astype(float)
    X.loc[fields.effectiveness.isna(), "effectiveness_unclear"] = np.nan
    X["discontinued"] = fields.discontinued.map({True: 1.0, False: 0.0})
    se = fields.side_effects.map(lambda s: [x.strip().lower() for x in s] if isinstance(s, list) else None)
    X["n_side_effects"] = se.map(lambda s: len(s) if s is not None else np.nan)
    top = se.iloc[tr].explode().dropna().value_counts().index[:top_side_effects]
    for name in top:
        X[f"se={name}"] = se.map(lambda s: float(name in s) if s is not None else np.nan)
    return X.to_numpy(np.float32), [f"llm:{c}" for c in X.columns]


# ------------------------------------------------------------------ LLM-written feature code, sandboxed-ish
# NOT a security boundary: AST filter + stripped builtins + timeout. It stops accidents and obvious
# misbehaviour from model-written code, not a determined attacker. Run on your own machine only.

SAFE_BUILTINS = {n: getattr(builtins, n) for n in (
    "abs all any bool dict enumerate filter float int isinstance len list map max min range round set "
    "sorted str sum tuple zip ValueError").split()}
BANNED_NAMES = {"eval", "exec", "open", "compile", "globals", "locals", "vars", "getattr", "setattr",
                "delattr", "input", "breakpoint", "exit", "quit", "help", "type", "object"}
BANNED_ATTRS = {"eval", "query", "system", "popen", "load", "save", "savetxt", "loadtxt", "fromfile", "tofile",
                "genfromtxt", "memmap", "ctypeslib", "lib", "io", "os", "sys", "pipe", "pickle"}
WRITERS = re.compile(r"^(read_|to_(csv|pickle|parquet|sql|json|excel|hdf|feather|clipboard|html|latex|stata|orc|xml))")
TIMEOUT_S = 10


def check_code(code):
    tree = ast.parse(code)
    for node in ast.walk(tree):
        if isinstance(node, (ast.Import, ast.ImportFrom, ast.Global, ast.Nonlocal)):
            raise ValueError("imports/global not allowed")
        if isinstance(node, ast.Attribute) and (node.attr.startswith("_") or node.attr in BANNED_ATTRS
                                                or WRITERS.match(node.attr)):
            raise ValueError(f"attribute not allowed: {node.attr}")
        if isinstance(node, ast.Name) and (node.id in BANNED_NAMES or node.id.startswith("__")):
            raise ValueError(f"name not allowed: {node.id}")
    if not any(isinstance(n, ast.FunctionDef) and n.name == "feature" for n in tree.body):
        raise ValueError("no top-level def feature(df)")


def _timeout(*_):
    raise TimeoutError(f"feature ran longer than {TIMEOUT_S}s")


def run_feature(code, df):
    """Run one LLM-written `feature(df)` on the allowed columns; return a float array or raise."""
    check_code(code)
    ns = {"__builtins__": SAFE_BUILTINS, "pd": pd, "np": np, "re": re}
    exec(compile(code, "<llm-feature>", "exec"), ns)
    alarm = hasattr(signal, "SIGALRM")
    if alarm:
        signal.signal(signal.SIGALRM, _timeout)
        signal.alarm(TIMEOUT_S)
    try:
        out = ns["feature"](df[FEATURE_COLUMNS].copy())
    finally:
        if alarm:
            signal.alarm(0)
    s = pd.to_numeric(pd.Series(np.asarray(out).ravel()), errors="coerce").astype(float)
    if len(s) != len(df):
        raise ValueError(f"returned {len(s)} values for {len(df)} rows")
    s = s.replace([np.inf, -np.inf], np.nan)
    if s.nunique() < 2:
        raise ValueError("constant or all-NaN output")
    return s.to_numpy(np.float32)


# ------------------------------------------------------------------ scoring

def _fit(X, y):
    return XGBClassifier(**XGB).fit(X, y)


def score(X, y, tr, te, folds):
    aucs, pras = [], []
    for a, b in folds:
        m = _fit(X[tr[a]], y[tr[a]])
        p = m.predict_proba(X[tr[b]])[:, 1]
        aucs.append(roc_auc_score(y[tr[b]], p))
        pras.append(average_precision_score(y[tr[b]], p))
    m = _fit(X[tr], y[tr])
    p = m.predict_proba(X[te])[:, 1]
    return {"cv_auc": round(float(np.mean(aucs)), 4), "cv_auc_std": round(float(np.std(aucs)), 4),
            "cv_pr_auc": round(float(np.mean(pras)), 4), "cv_pr_auc_std": round(float(np.std(pras)), 4),
            "holdout_auc": round(float(roc_auc_score(y[te], p)), 4),
            "holdout_pr_auc": round(float(average_precision_score(y[te], p)), 4),
            "n_features": int(X.shape[1])}, m, p


def select_proposed(base, y, tr, te, folds, base_cv_auc, df, ideas):
    """Greedy forward pass over LLM-proposed features: keep one only if it raises mean CV AUC."""
    kept_X, kept_names, log, best = [], [], [], base_cv_auc
    for idea in ideas:
        entry = {"name": idea.name, "rationale": idea.rationale, "code": idea.code}
        try:
            col = run_feature(idea.code, df)
        except Exception as e:  # rejected code is logged, never fatal
            log.append(entry | {"status": "rejected", "reason": f"{type(e).__name__}: {e}"[:200]})
            continue
        X = np.hstack([base] + kept_X + [col[:, None]])
        r, _, _ = score(X, y, tr, te, folds)
        lift = r["cv_auc"] - best
        entry |= {"status": "kept" if lift > 0 else "dropped", "cv_auc_with": r["cv_auc"], "cv_lift": round(lift, 4)}
        if lift > 0:
            kept_X.append(col[:, None])
            kept_names.append(f"prop:{idea.name}")
            best = r["cv_auc"]
        log.append(entry)
    return (np.hstack(kept_X) if kept_X else np.empty((len(df), 0), np.float32)), kept_names, log


# ------------------------------------------------------------------ explain + calibrate the final model

def explain(model, X_te, names, path, top=20):
    sv = shap.TreeExplainer(model).shap_values(X_te)
    imp = pd.Series(np.abs(sv).mean(axis=0), index=names).sort_values(ascending=False)
    by_block = imp.groupby(lambda n: n.split(":")[0]).sum().sort_values(ascending=False)
    t = imp.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(6, 0.28 * len(t) + 1))
    ax.barh(t.index, t.values, color="black")
    ax.set_xlabel("mean |SHAP| on holdout")
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return ([{"feature": k, "mean_abs_shap": round(float(v), 4)} for k, v in imp.head(top).items()],
            {k: round(float(v), 4) for k, v in by_block.items()})


def calibration(y_te, p, path):
    frac, mean = calibration_curve(y_te, p, n_bins=10, strategy="quantile")
    fig, ax = plt.subplots(figsize=(4, 4))
    ax.plot([0, 1], [0, 1], color="0.7", lw=1, ls="--")
    ax.plot(mean, frac, color="black", marker="o", ms=3)
    ax.set_xlabel("predicted P(low rating)")
    ax.set_ylabel("observed rate")
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return {"brier": round(float(brier_score_loss(y_te, p)), 4),
            "bins": [{"predicted": round(float(a), 3), "observed": round(float(b), 3)} for a, b in zip(mean, frac)]}


def plot_ladder(framings, path):
    """Holdout AUC with bootstrap 95% CI per rung, one line per framing."""
    fig, ax = plt.subplots(figsize=(6, 3))
    for (name, rungs), style, off in zip(framings.items(), ("-o", "--s", ":^"), (-0.06, 0.06, 0.0)):
        x = np.arange(len(rungs)) + off
        y = [r["holdout_auc"] for r in rungs]
        err = [[r["holdout_auc"] - r["holdout_auc_ci"][0] for r in rungs], [r["holdout_auc_ci"][1] - r["holdout_auc"] for r in rungs]]
        ax.errorbar(x, y, yerr=err, fmt=style, color="black", ecolor="0.55", capsize=3, ms=4, label=name.replace("_", " "))
    ax.set_xticks(range(len(rungs)), [r["rung"] for r in rungs])
    ax.set_ylabel("holdout AUC (95% bootstrap CI)", fontsize=8)
    ax.legend(fontsize=7, frameon=False)
    ax.tick_params(labelsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ------------------------------------------------------------------ uncertainty

BOOT = 1000


def _ci(a):
    return [round(float(v), 4) for v in np.percentile(a, [2.5, 97.5])]


def verdict(delta_ci):
    """Plain-language call on a rung's lift: only 'lift' when the 95% CI of the paired delta excludes 0."""
    return "lift" if delta_ci[0] > 0 else "loss" if delta_ci[1] < 0 else "no detectable lift"


def bootstrap(y, probs, b=None):
    """Percentile CIs for holdout AUC/PR-AUC per model, and a paired bootstrap of each model vs the one before.

    Paired = the same resampled rows score both models, so shared row difficulty cancels out of the delta.
    """
    rng = np.random.default_rng(SEED)
    s = []
    for _ in range(b or BOOT):
        i = rng.integers(0, len(y), len(y))
        if y[i].min() != y[i].max():
            s.append([[roc_auc_score(y[i], p[i]), average_precision_score(y[i], p[i])] for p in probs])
    s = np.array(s)
    out = []
    for r in range(len(probs)):
        d = {"holdout_auc_ci": _ci(s[:, r, 0]), "holdout_pr_auc_ci": _ci(s[:, r, 1])}
        if r:
            for name, j, f in (("auc", 0, roc_auc_score), ("pr_auc", 1, average_precision_score)):
                delta = s[:, r, j] - s[:, r - 1, j]
                d[f"delta_{name}"] = {"point": round(float(f(y, probs[r]) - f(y, probs[r - 1])), 4),
                                      "ci": _ci(delta), "p_gt_0": round(float((delta > 0).mean()), 3)}
            d["verdict"] = verdict(d["delta_auc"]["ci"])
        out.append(d)
    return out


# ------------------------------------------------------------------ one full ladder

def run(df, emb, fields, ideas, y, tr, te, folds, log=print):
    """Score every rung on one framing. Returns metrics per rung plus what later stages need."""
    blocks = [("tabular", *tabular(df, tr)), ("tfidf", *tfidf(df, tr)),
              ("embeddings", *embeddings(emb, tr)), ("llm_fields", *llm_fields(fields, tr))]
    X, names, rungs, probs = np.empty((len(df), 0), np.float32), [], [], []
    for rung, Xb, nb in blocks:
        X, names = np.hstack([X, Xb]), names + nb
        r, model, p = score(X, y, tr, te, folds)
        rungs.append({"rung": rung} | r)
        probs.append(p)
        log(f"   {rung:12s} cv auc {r['cv_auc']:.3f}  holdout auc {r['holdout_auc']:.3f}")
    Xp, kept, plog = select_proposed(X, y, tr, te, folds, rungs[-1]["cv_auc"], df, ideas)
    X, names = np.hstack([X, Xp]), names + kept
    r, model, p = score(X, y, tr, te, folds)
    rungs.append({"rung": "llm_proposed"} | r)
    probs.append(p)
    log(f"   {'llm_proposed':12s} cv auc {r['cv_auc']:.3f}  holdout auc {r['holdout_auc']:.3f}  kept {kept}")
    for r, b in zip(rungs, bootstrap(y[te], probs)):
        r.update(b)
    return {"rungs": rungs, "kept": kept, "log": plog, "blocks": blocks, "model": model, "X": X,
            "names": names, "probs": probs}


FIELD_COLUMNS = {"sentiment": ["llm:sentiment"], "effectiveness": ["llm:effectiveness", "llm:effectiveness_unclear"],
                 "severity": ["llm:severity"], "discontinued": ["llm:discontinued"]}


def sensitivity(res, drop_fields, y, tr, te, folds):
    """Re-score the llm_fields rung without the columns of fields whose kappa is unreliable."""
    drop = {c for f in drop_fields for c in FIELD_COLUMNS[f]}
    _, Xl, nl = res["blocks"][3]
    keep = [i for i, n in enumerate(nl) if n not in drop]
    X = np.hstack([b[1] for b in res["blocks"][:3]] + [Xl[:, keep]])
    r, _, p = score(X, y, tr, te, folds)
    b = bootstrap(y[te], [res["probs"][3], p])[1]  # paired vs the full llm_fields rung
    return {"excluded_fields": list(drop_fields), "excluded_columns": sorted(drop)} | r | b
