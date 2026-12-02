"""Feature engineering shared by training (Part B) and serving (Part E).

build_features(df, freq_counts) is ALWAYS the first step of every saved pipeline:
    FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
so the training-set restaurant counts travel inside the pickled pipeline and are never
recomputed from new data (training-serving skew cannot occur).

Availability decisions (order time = the moment the ETA / risk is shown):
  KEPT     rider_load       platform-side state of the dispatch system, known at that moment
  EXCLUDED prep_time_min    realised kitchen time, only observed after the kitchen has worked;
                            the restaurant's historical average (avg_prep_min) is used instead
"""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

SEED = 42
TARGET = "delivery_time_min"

# Fallback for notebook environments where __file__ is not defined
try:
    _ROOT = Path(__file__).resolve().parents[1]
except NameError:
    _ROOT = Path.cwd()

_REST = pd.read_csv(_ROOT / "data" / "restaurants.csv")
assert _REST["restaurant_id"].is_unique

# raw columns a request/row must carry for build_features to work (serving contract)
RAW_INPUT_COLS = ["order_ts", "restaurant_id", "city", "items", "order_value_inr", "distance_km",
                  "rider_load", "weather", "payment_mode", "promo_used"]
NUM = ["items", "order_value_inr", "distance_km", "rider_load", "promo_used",
       "hour", "is_peak", "hour_sin", "hour_cos", "rest_freq",
       "dist_x_rain", "dist_x_peak", "rating", "avg_prep_min", "price_tier"]
CAT = ["city", "weather", "payment_mode", "cuisine", "dist_band"]
FEATURE_COLS = NUM + CAT
# columns that must never reach the model (checked by tests and by the leakage register)
FORBIDDEN = ["order_id", "customer_id", "restaurant_id", "order_ts", "cancelled", "refund_issued",
             "delivery_time_min", "prep_time_min", "is_value_outlier"]


def build_features(df, freq_counts):
    """Raw order rows -> model features. Pure function: no state, no target, no fitting."""
    missing = [c for c in RAW_INPUT_COLS if c not in df.columns]
    if missing:
        raise ValueError(f"missing input columns: {missing}")
    d = df.merge(_REST, on="restaurant_id", how="left")        # (a) restaurant attributes
    assert len(d) == len(df)
    ts = pd.to_datetime(d["order_ts"])
    d["hour"] = ts.dt.hour                                      # (b) hour and peak flag 19..21
    d["is_peak"] = d["hour"].between(19, 21).astype(int)
    d["hour_sin"] = np.sin(2 * np.pi * d["hour"] / 24)          # (c) cyclical encoding
    d["hour_cos"] = np.cos(2 * np.pi * d["hour"] / 24)
    d["rest_freq"] = d["restaurant_id"].map(freq_counts).fillna(0).astype(float)   # (d) 0 if unseen
    rain = d["weather"].isin(["rain", "heavy_rain"]).astype(int)
    d["dist_x_rain"] = d["distance_km"] * rain                  # (e) interactions
    d["dist_x_peak"] = d["distance_km"] * d["is_peak"]
    d["dist_band"] = (pd.cut(d["distance_km"], [0, 3, 6, np.inf], right=False,
                             labels=["short", "medium", "long"])
                        .astype(object).where(d["distance_km"].notna(), "missing"))   # (e) binned
    for c in CAT:
        d[c] = d[c].astype(object)
    d[NUM] = d[NUM].astype(float)
    return d[FEATURE_COLS]


def make_preprocessor(drop_first=True):
    """Imputation + scaling + one-hot, fitted on training data only (inside the pipeline)."""
    num = Pipeline([("imp", SimpleImputer(strategy="median")), ("sc", StandardScaler())])
    cat = Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                    ("oh", OneHotEncoder(drop="first" if drop_first else None,
                                         handle_unknown="ignore", sparse_output=False))])
    return ColumnTransformer([("num", num, NUM), ("cat", cat, CAT)])


def build_pipeline(model, freq_counts, drop_first=True):
    """build_features -> preprocessing -> model. drop_first=True for the linear family."""
    fe = FunctionTransformer(build_features, kw_args={"freq_counts": freq_counts})
    return Pipeline([("fe", fe), ("pre", make_preprocessor(drop_first)), ("model", model)])


def xy(df):
    """Split a frame into raw inputs and the target (the target never enters the pipeline)."""
    return df.drop(columns=[TARGET]), df[TARGET].to_numpy(dtype=float)


def eta_validation_split(train):
    """THE ETA validation split: defined once, reused for every val_rmse, the random-forest
    OOB comparison and XGBoost early stopping."""
    return train_test_split(train, test_size=0.2, random_state=SEED)