"""Item-based collaborative filtering (Part C), implemented exactly as specified in the brief.

fit_item_cf(ratings): user means over the user's own ratings, mean-centred user-item matrix (unrated = 0),
item-item cosine similarity between the mean-centred restaurant columns.
predict(model, u, i): take the restaurants u rated that have positive similarity to i, keep the (at most) 10 with the
highest similarity (ties broken by the smaller restaurant_id) and predict
    mean_u + sum(sim * u's centred rating) / sum(|sim|).
No positive-similarity neighbour -> u's mean; u has no rating at all -> global mean of the fitted ratings.
Predictions are NOT clipped to [1, 5] (the brief's formula); clip_1_5 is provided for production use.
"""
import numpy as np

K_NEIGHBOURS = 10


def fit_item_cf(ratings, n_users, n_items):
    """ratings: DataFrame with user_id, restaurant_id, rating. Index 0 of each axis is an unused placeholder."""
    u = ratings["user_id"].to_numpy(dtype=int)
    i = ratings["restaurant_id"].to_numpy(dtype=int)
    r = ratings["rating"].to_numpy(dtype=float)
    R = np.zeros((n_users + 1, n_items + 1))
    M = np.zeros(R.shape, dtype=bool)
    R[u, i] = r
    M[u, i] = True
    cnt = M.sum(axis=1)
    mean = np.divide(R.sum(axis=1), cnt, out=np.full(len(cnt), np.nan), where=cnt > 0)
    C = np.where(M, R - np.nan_to_num(mean)[:, None], 0.0)          # mean-centred; unrated entries count as 0
    norms = np.linalg.norm(C, axis=0)
    denom = np.outer(norms, norms)
    S = np.divide(C.T @ C, denom, out=np.zeros_like(denom), where=denom > 0)   # cosine similarity, 0 if a column is all 0
    np.fill_diagonal(S, 0.0)
    return {"M": M, "C": C, "S": S, "cnt": cnt, "mean": mean, "global_mean": float(r.mean()),
            "n_users": n_users, "n_items": n_items}


def predict(model, u, i, k=K_NEIGHBOURS):
    """Return (prediction, source) where source is 'neighbours', 'user_mean' or 'global_mean'."""
    if u > model["n_users"] or model["cnt"][u] == 0:
        return model["global_mean"], "global_mean"
    rated = np.flatnonzero(model["M"][u])
    sims = model["S"][i, rated]
    keep = sims > 0
    if not keep.any():
        return float(model["mean"][u]), "user_mean"
    cand, s = rated[keep], sims[keep]
    order = np.lexsort((cand, -s))[:k]                  # primary: higher similarity; tie: smaller restaurant_id
    cand, s = cand[order], s[order]
    pred = model["mean"][u] + float((s * model["C"][u, cand]).sum() / np.abs(s).sum())
    return float(pred), "neighbours"


def recommend_top_n(model, u, n=5):
    """Top-n restaurants NOT already rated by u in the fitted ratings; ordered by predicted rating (rounded to
    6 decimals) descending, ties broken by the smaller restaurant_id."""
    cands = [i for i in range(1, model["n_items"] + 1) if not (u <= model["n_users"] and model["M"][u, i])]
    scored = sorted(((-round(predict(model, u, i)[0], 6), i) for i in cands))
    return [(i, -neg) for neg, i in scored[:n]]


def clip_1_5(x):
    return np.clip(x, 1.0, 5.0)