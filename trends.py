"""Stage 3: embed reviews -> k-means topics -> LLM names topics -> topic share over time -> flag emerging topics."""
import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from pydantic import BaseModel
from sklearn.cluster import KMeans
from sklearn.feature_extraction.text import TfidfVectorizer

import llm

K = 12
RECENT_MONTHS = 12
Z_EMERGING = 2.0


class TopicName(BaseModel):
    name: str
    description: str


NAME_PROMPT = """These patient drug reviews were clustered together by text embedding.
Distinctive terms: {terms}

Reviews closest to the cluster center:
{examples}

Give the cluster a short name (2-5 words, e.g. "weight gain on birth control") and a one-sentence description.
Name what the reviews are about, not the sentiment alone."""


def topics(df, emb, k=K):
    """Returns (topic id per row, list of topic dicts)."""
    k = min(k, len(df) // 10)
    x = emb / np.linalg.norm(emb, axis=1, keepdims=True)
    km = KMeans(k, n_init=10, random_state=42).fit(x)
    labels = km.labels_

    tf = TfidfVectorizer(stop_words="english", min_df=3, max_features=5000)
    t = tf.fit_transform(df.review)
    vocab = np.array(tf.get_feature_names_out())
    overall = np.asarray(t.mean(axis=0)).ravel()

    out = []
    for c in range(k):
        idx = np.where(labels == c)[0]
        lift = np.asarray(t[idx].mean(axis=0)).ravel() - overall
        near = idx[np.argsort(-(x[idx] @ km.cluster_centers_[c]))[:8]]
        try:
            named = llm.ask(NAME_PROMPT.format(
                terms=", ".join(vocab[np.argsort(-lift)[:12]]),
                examples="\n".join(f"- {r[:300]}" for r in df.review.iloc[near])), schema=TopicName)
        except llm.Pending:
            continue
        out.append({"topic": c, "name": named.name, "description": named.description, "n": len(idx)})
    return labels, out


def emerging(df, labels, topic_list):
    """Two-proportion z-test: topic share in the last RECENT_MONTHS vs everything before."""
    cutoff = df.date.max() - pd.DateOffset(months=RECENT_MONTHS)
    recent = (df.date > cutoff).to_numpy()
    n1, n0 = recent.sum(), (~recent).sum()
    for t in topic_list:
        hit = labels == t["topic"]
        p1, p0 = hit[recent].mean(), hit[~recent].mean()
        p = hit.mean()
        se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n0)) if n1 and n0 else np.nan
        t.update(share_recent=round(float(p1), 4), share_before=round(float(p0), 4),
                 n_recent=int(hit[recent].sum()), z=round(float((p1 - p0) / se), 2) if se else None)
        t["emerging"] = bool(t["z"] is not None and t["z"] >= Z_EMERGING)
    window = {"recent_from": str(cutoff.date()), "recent_to": str(df.date.max().date()),
              "n_recent": int(n1), "n_before": int(n0)}
    return topic_list, window


def plot_share(df, labels, topic_list, path):
    """Quarterly topic share, one small panel per topic, emerging topics drawn heavier."""
    q = df.date.dt.to_period("Q")
    share = pd.crosstab(q, labels, normalize="index")
    counts = q.value_counts().sort_index()
    share = share[counts.reindex(share.index) >= 20]  # quarters with <20 reviews are too noisy to plot
    cols = 4
    rows = -(-len(topic_list) // cols)
    fig, axes = plt.subplots(rows, cols, figsize=(3.2 * cols, 2.2 * rows), sharex=True, squeeze=False)
    for ax, t in zip(axes.flat, topic_list):
        s = share.get(t["topic"], pd.Series(0.0, index=share.index))
        ax.plot(s.index.to_timestamp(), s.values, color="black", lw=2.2 if t["emerging"] else 1)
        ax.set_title(t["name"][:32] + (" *" if t["emerging"] else ""), fontsize=8)
        ax.tick_params(labelsize=7)
    for ax in list(axes.flat)[len(topic_list):]:
        ax.axis("off")
    fig.suptitle("Topic share by quarter (* = emerging, z >= 2 in last 12 months)", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
