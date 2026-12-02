"""Part A: cleaning, outlier flagging and train-only imputation for orders.csv.

Design rules
* Every function returns new objects and never mutates its inputs.
* Anything that is *learned* from data (IQR fences, medians, mode) is learned from the
  training set only and then applied unchanged to the test set.
* order_value_inr and items are never altered or removed for being extreme: Part C needs
  the abnormal baskets intact.
"""
import numpy as np
import pandas as pd

CANON_CITIES = ["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
MISS_COLS = ["distance_km", "prep_time_min", "rider_load", "weather"]
NUMERIC_IMPUTE = ["distance_km", "prep_time_min", "rider_load"]
TS_START = pd.Timestamp("2026-01-01 00:00")
TS_END = pd.Timestamp("2026-04-30 23:59")
REQUIRED_COLS = {
    "order_id", "customer_id", "restaurant_id", "order_ts", "city", "items",
    "order_value_inr", "distance_km", "prep_time_min", "rider_load", "weather",
    "payment_mode", "promo_used", "delivery_time_min", "cancelled", "refund_issued",
}
ISO_PATTERN = r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}$"      # year-first strings
DMY_PATTERN = r"^\d{2}/\d{2}/\d{4} \d{2}:\d{2}$"      # day-first strings


def load_raw(path="data/orders.csv"):
    """keep_default_na=False keeps the text 'NA' as text until cleaning step 2;
    na_values=[''] still turns genuinely empty cells into missing values."""
    return pd.read_csv(path, keep_default_na=False, na_values=[""])


def _log_row(step, d):
    return {"step": step, "rows": int(len(d)),
            "missing_cells": int(d[MISS_COLS].isna().sum().sum())}


def clean_orders(df, return_log=False):
    """Apply cleaning steps 1-4 in order. Returns the cleaned frame, or
    (frame, log DataFrame) when return_log=True."""
    absent = REQUIRED_COLS - set(df.columns)
    if absent:
        raise ValueError(f"orders table is missing columns: {sorted(absent)}")
    log = [_log_row("raw file", df)]

    # step 1: exact duplicate rows, keep first occurrence
    out = df.drop_duplicates(keep="first").copy()
    log.append(_log_row("1 remove duplicates", out))

    # step 2: strings (strip, city title case, Bangalore -> Bengaluru, text NA -> real missing)
    out["city"] = (out["city"].astype(str).str.strip().str.title()
                   .replace({"Bangalore": "Bengaluru"}))
    w = out["weather"].astype("object")
    w = w.where(w.isna(), w.astype(str).str.strip())
    out["weather"] = w.mask(w == "NA", np.nan)
    log.append(_log_row("2 standardise strings", out))

    # step 3: types. Value text such as 'INR 1,240' -> 1240.0
    v = out["order_value_inr"].astype(str).str.replace(r"[^0-9.\-]", "", regex=True)
    out["order_value_inr"] = pd.to_numeric(v.replace("", np.nan)).astype(float)
    # each of the two timestamp formats is parsed with its OWN explicit format string
    s = out["order_ts"].astype(str).str.strip()
    is_iso, is_dmy = s.str.match(ISO_PATTERN), s.str.match(DMY_PATTERN)
    if not (is_iso | is_dmy).all():
        bad = s[~(is_iso | is_dmy)].head().tolist()
        raise ValueError(f"unrecognised order_ts format, examples: {bad}")
    iso_part = pd.to_datetime(s.where(is_iso), format="%Y-%m-%d %H:%M")
    dmy_part = pd.to_datetime(s.where(is_dmy), format="%d/%m/%Y %H:%M")
    out["order_ts"] = iso_part.fillna(dmy_part)
    log.append(_log_row("3 correct types", out))

    # step 4: impossible values (items == 0, negative distance). NaN distance is kept.
    bad = (out["items"] == 0) | (out["distance_km"] < 0)
    out = out.loc[~bad].reset_index(drop=True)
    log.append(_log_row("4 remove impossible values", out))
    return (out, pd.DataFrame(log)) if return_log else out


def assert_clean(df):
    """Fail loudly if any cleaning guarantee is broken."""
    assert not df.duplicated().any(), "duplicate rows remain"
    assert set(df["city"].unique()) == set(CANON_CITIES), f"city values: {sorted(df['city'].unique())}"
    assert (df["items"] >= 1).all(), "items < 1 found"
    assert (df["distance_km"].dropna() > 0).all(), "non-positive distance_km found"
    assert df["order_ts"].notna().all(), "unparsed order_ts"
    assert df["order_ts"].between(TS_START, TS_END).all(), "order_ts outside 2026-01-01..2026-04-30 23:59"
    assert pd.api.types.is_numeric_dtype(df["order_value_inr"]), "order_value_inr is not numeric"
    assert df["order_id"].is_unique, "order_id not unique"


def flag_outliers(train, test):
    """Add is_value_outlier using IQR fences computed on TRAIN only. Rows are kept."""
    q1, q3 = train["order_value_inr"].quantile([0.25, 0.75])
    iqr = q3 - q1
    lo, hi = float(q1 - 1.5 * iqr), float(q3 + 1.5 * iqr)
    tr, te = train.copy(), test.copy()
    for d in (tr, te):
        d["is_value_outlier"] = ((d["order_value_inr"] < lo) | (d["order_value_inr"] > hi)).astype(int)
    info = {"q1": float(q1), "q3": float(q3), "iqr": float(iqr), "lower": lo, "upper": hi,
            "train_flagged": int(tr["is_value_outlier"].sum()),
            "test_flagged": int(te["is_value_outlier"].sum())}
    return tr, te, info


def impute_train_test(train, test):
    """Medians (numeric) and mode (weather) learned on TRAIN only, applied to both."""
    medians = train[NUMERIC_IMPUTE].median()
    weather_mode = train["weather"].mode(dropna=True).iloc[0]
    tr, te = train.copy(), test.copy()
    for d in (tr, te):
        for c in NUMERIC_IMPUTE:
            d[c] = d[c].fillna(medians[c])
        d["weather"] = d["weather"].fillna(weather_mode)
        assert d[MISS_COLS].isna().sum().sum() == 0, "missing values remain after imputation"
    params = {**{c: float(medians[c]) for c in NUMERIC_IMPUTE}, "weather_mode": str(weather_mode)}
    return tr, te, params