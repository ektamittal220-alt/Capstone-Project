"""Data drift detection: two-sample Kolmogorov-Smirnov test and Population Stability Index (PSI).

PSI = sum over bins of (actual share - expected share) * ln(actual share / expected share), 10 bins whose edges are the reference
quantiles, with 1e-4 used for an empty bin. Features with few distinct values have coinciding quantile edges: duplicates are dropped and
the actual number of bins is reported (a feature that collapses to one bin has PSI 0 by definition). Actual values outside the
reference range are counted in the first / last bin, so a large shift shows up as a large PSI instead of being ignored.
"""
import numpy as np
import pandas as pd
from scipy import stats

NUMERIC_INPUTS = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used"]
WEATHER_CATEGORIES = ["clear", "rain", "heavy_rain", "missing"]
EMPTY_BIN = 1e-4


def flag(psi):
    return "no drift" if psi < 0.1 else ("monitor" if psi <= 0.2 else "significant drift")


def psi_from_shares(expected, actual):
    e = np.where(np.asarray(expected, float) == 0, EMPTY_BIN, expected)
    a = np.where(np.asarray(actual, float) == 0, EMPTY_BIN, actual)
    return float(np.sum((a - e) * np.log(a / e)))


def psi_numeric(reference, actual, bins=10):
    """Return (psi, number of bins actually used). Missing values are ignored."""
    ref = pd.Series(reference).dropna().to_numpy(float)
    act = pd.Series(actual).dropna().to_numpy(float)
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    if len(edges) < 2:
        return 0.0, 1
    exp = np.histogram(ref, bins=edges)[0] / len(ref)
    act_share = np.histogram(np.clip(act, edges[0], edges[-1]), bins=edges)[0] / len(act)
    n_bins = len(edges) - 1
    return (0.0 if n_bins == 1 else psi_from_shares(exp, act_share)), n_bins


def psi_weather(reference, actual):
    def shares(s):
        return s.fillna("missing").value_counts(normalize=True).reindex(WEATHER_CATEGORIES, fill_value=0.0).to_numpy()
    return psi_from_shares(shares(pd.Series(reference)), shares(pd.Series(actual)))


def drift_table(reference, actual, model_inputs):
    """One row per monitored input: PSI, bins used, flag, KS statistic and p-value. Inputs that the model does not use are still
    monitored (they can reveal upstream data problems) and marked 'not a model feature'."""
    rows = []
    for col in NUMERIC_INPUTS:
        psi, n_bins = psi_numeric(reference[col], actual[col])
        ks = stats.ks_2samp(reference[col].dropna(), actual[col].dropna())
        rows.append([col, "model feature" if col in model_inputs else "not a model feature", n_bins, psi, flag(psi),
                     float(ks.statistic), float(ks.pvalue)])
    psi = psi_weather(reference["weather"], actual["weather"])
    rows.append(["weather (clear, rain, heavy_rain, missing)", "model feature" if "weather" in model_inputs else "not a model feature",
                 len(WEATHER_CATEGORIES), psi, flag(psi), np.nan, np.nan])
    return pd.DataFrame(rows, columns=["input", "role", "bins used", "PSI", "flag", "KS statistic", "KS p-value"])


def make_shifted(test, seed=42, shift_km=4.0, heavy_share=0.25):
    """Shifted copy of the test set: distance_km + shift_km, and rows of every other weather value (missing included) relabelled
    heavy_rain at random (seed 42) until heavy_rain is exactly heavy_share of the rows (rounded to a whole row)."""
    out = test.copy()
    out["distance_km"] = out["distance_km"] + shift_km
    target = int(round(heavy_share * len(out)))
    current = int((out["weather"] == "heavy_rain").sum())
    candidates = out.index[out["weather"].ne("heavy_rain")]           # NaN counts as "not heavy_rain"
    n_new = max(target - current, 0)
    chosen = np.random.default_rng(seed).choice(candidates.to_numpy(), size=n_new, replace=False)
    out["weather"] = out["weather"].astype(object)
    out.loc[chosen, "weather"] = "heavy_rain"
    assert int((out["weather"] == "heavy_rain").sum()) == target
    return out, current, n_new, target
