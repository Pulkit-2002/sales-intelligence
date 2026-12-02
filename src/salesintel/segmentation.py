"""Customer segmentation with RFM features and K-Means (k chosen by silhouette)."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def rfm(df: pd.DataFrame) -> pd.DataFrame:
    snap = df["order_date"].max() + pd.Timedelta(days=1)
    g = df.groupby("customer_id").agg(recency=("order_date", lambda s: (snap - s.max()).days),
                                      frequency=("order_id", "nunique"), monetary=("revenue", "sum"))
    return g


def segment(df: pd.DataFrame, k_range=range(2, 7), seed: int = 0) -> tuple[pd.DataFrame, dict]:
    feats = rfm(df)
    x = StandardScaler().fit_transform(np.column_stack([
        feats["recency"], np.log1p(feats["frequency"]), np.log1p(feats["monetary"])]))
    sample = np.random.default_rng(seed).choice(len(x), size=min(4000, len(x)), replace=False)
    scores = {}
    for k in k_range:
        labels = KMeans(k, n_init=10, random_state=seed).fit_predict(x)
        scores[k] = float(silhouette_score(x[sample], labels[sample]))
    best_k = max(scores, key=scores.get)
    feats["cluster"] = KMeans(best_k, n_init=10, random_state=seed).fit_predict(x)

    prof = feats.groupby("cluster").agg(customers=("monetary", "size"), recency=("recency", "mean"),
                                        frequency=("frequency", "mean"), monetary=("monetary", "mean")).round(1)
    # Label by position relative to the overall medians (descriptive, not a causal claim).
    med = feats[["recency", "frequency", "monetary"]].median()

    def label(r):
        if r["monetary"] > med["monetary"] and r["recency"] <= med["recency"]:
            return "Champions"
        if r["monetary"] > med["monetary"]:
            return "At-risk high value"
        if r["recency"] <= med["recency"]:
            return "Active low spend"
        return "Lapsed low spend"

    prof["label"] = prof.apply(label, axis=1)
    feats["segment"] = feats["cluster"].map(prof["label"])
    return feats.reset_index(), {"silhouette_by_k": {int(k): round(v, 3) for k, v in scores.items()},
                                 "chosen_k": int(best_k), "profile": prof.reset_index().to_dict("records")}
