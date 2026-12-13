"""Group countries into power-mix archetypes with k-means.

Features are the eight source shares (percentage points) in the end year.
They are left unscaled on purpose: every feature is already a share of the same
whole, so a 10-point gap in coal means the same as a 10-point gap in solar, and
the cluster centres read directly as "an average mix".
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

from . import config

LABELS = {s.key: s.label for s in config.SOURCES}


def mix_matrix(panel: pd.DataFrame, countries: list[str], year: int = config.END_YEAR) -> pd.DataFrame:
    cols = [f"{k}_share" for k in config.SOURCE_KEYS]
    sub = panel[(panel["year"] == year) & panel["country"].isin(countries)].set_index("country")
    out = sub[cols].loc[countries]
    out.columns = list(config.SOURCE_KEYS)
    return out


def silhouette_by_k(X: pd.DataFrame, ks=range(3, 9), seed: int = 42) -> pd.Series:
    scores = {}
    for k in ks:
        labels = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(X)
        scores[k] = silhouette_score(X, labels)
    return pd.Series(scores, name="silhouette")


def name_centroid(centroid: pd.Series) -> str:
    """Readable archetype name from a cluster's average mix."""
    top = centroid.sort_values(ascending=False)
    if top.iloc[0] >= 50:
        return f"{LABELS[top.index[0]]}-led"
    # No single source dominates. Name the three largest rather than calling the
    # group "low-carbon": members can sit far from the average mix.
    return "Diversified: " + ", ".join(LABELS[k] for k in top.index[:3])


@dataclass
class ClusterResult:
    k: int
    silhouette: pd.Series
    labels: pd.Series        # country -> cluster name
    centroids: pd.DataFrame  # cluster name -> mean share per source
    sizes: pd.Series


def fit_archetypes(X: pd.DataFrame, k: int | None = None, seed: int = 42) -> ClusterResult:
    sil = silhouette_by_k(X, seed=seed)
    k = int(sil.idxmax()) if k is None else k
    model = KMeans(n_clusters=k, n_init=50, random_state=seed).fit(X)
    centroids = pd.DataFrame(model.cluster_centers_, columns=X.columns)
    names = [name_centroid(row) for _, row in centroids.iterrows()]
    # Disambiguate repeats, e.g. two "Coal-led" groups at different intensities.
    seen: dict[str, int] = {}
    for i, n in enumerate(names):
        seen[n] = seen.get(n, 0) + 1
        if seen[n] > 1:
            names[i] = f"{n} ({seen[n]})"
    centroids.index = names
    labels = pd.Series(np.array(names)[model.labels_], index=X.index, name="archetype")
    order = centroids[list(config.FOSSIL_KEYS)].sum(axis=1).sort_values(ascending=False).index
    centroids = centroids.loc[order]
    sizes = labels.value_counts().reindex(order)
    return ClusterResult(k=k, silhouette=sil, labels=labels, centroids=centroids, sizes=sizes)
