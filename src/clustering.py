"""Clustering helpers for Part C."""
import numpy as np
from scipy.spatial.distance import cdist


def dunn_index(X, labels):
    """Dunn index from the definition:
    (minimum distance between two points in DIFFERENT clusters) / (maximum distance between two points in the SAME cluster).
    Higher = compact, well-separated clusters. It is driven by single extreme points, so read it with the WCSS table."""
    X, labels = np.asarray(X, dtype=float), np.asarray(labels)
    ks = np.unique(labels)
    if len(ks) < 2:
        raise ValueError("Dunn index needs at least two clusters")
    D = cdist(X, X)
    intra = max(D[np.ix_(labels == k, labels == k)].max() for k in ks)
    inter = min(D[np.ix_(labels == a, labels == b)].min() for n, a in enumerate(ks) for b in ks[n + 1:])
    return float(inter / intra)