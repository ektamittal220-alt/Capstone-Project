"""Part B, Stage 1: delivery-time (ETA) regression.

Run from the repository root:   PYTHONPATH=. python scripts/partB_eta.py
Writes: experiments/experiment_log.csv, models/eta_pipeline.joblib, reports/partB_eta_model.md
Protocol: the test set is NOT touched until one model has been selected on cross-validation
(5-fold, seed 42) of the training set. It is then evaluated once (FINAL row).
"""
import csv
import hashlib
import json
import sys
import time
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from scipy.stats import randint, uniform
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.inspection import permutation_importance
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, RandomizedSearchCV, cross_val_score
from sklearn.neighbors import KNeighborsRegressor
from xgboost import XGBRegressor

from src import features as ft
from src.reporting import md, sha256

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 42
np.random.seed(SEED)
T0 = time.time()
LOG_PATH, MODEL_PATH, REPORT = Path("experiments/experiment_log.csv"), Path("models/eta_pipeline.joblib"), Path("reports/partB_eta_model.md")
for p in (LOG_PATH.parent, MODEL_PATH.parent, REPORT.parent):
    p.mkdir(exist_ok=True)
for f in ("train.csv", "test.csv", "restaurants.csv"):
    if not (Path("data") / f).exists():
        sys.exit(f"data/{f} missing: run data/generate_data.py and scripts/partA_clean_and_audit.py first")


def rmse(y, p):
    return float(np.sqrt(mean_squared_error(y, p)))


def say(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


def to_py(v):
    return v.item() if hasattr(v, "item") else v


# ------------------------------------------------------------------ data, split, protocol objects
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
freq = {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}   # no target used
X_train, y_train = ft.xy(train)
X_test, y_test = ft.xy(test)                      # held back: used only after selection
tr80, val20 = ft.eta_validation_split(train)      # THE ETA validation split (80/20, seed 42)
X_tr80, y_tr80 = ft.xy(tr80)
X_val, y_val = ft.xy(val20)
CV = KFold(n_splits=5, shuffle=True, random_state=SEED)
SCORING = "neg_root_mean_squared_error"
DATA_VERSION = sha256("data/train.csv")
assert len(DATA_VERSION) == 64
say(f"train {len(train)}, test {len(test)}, ETA split {len(tr80)}/{len(val20)}, data_version {DATA_VERSION[:12]}...")

RUNS = {}          # run_id -> dict(model, make, params, cv_mean, cv_std, val)
LOG_ROWS = []


def assert_no_es(pipe):
    m = pipe.named_steps["model"]
    if hasattr(m, "get_params"):
        assert m.get_params().get("early_stopping_rounds") is None, "early stopping inside a CV'd estimator"


def cv_rmse(make):
    pipe = make()
    assert_no_es(pipe)
    s = -cross_val_score(pipe, X_train, y_train, cv=CV, scoring=SCORING)
    return float(s.mean()), float(s.std(ddof=0))


def record(run_id, model_name, make, params, cv, notes="", val=None):
    """Log one run: CV on the whole training set + validation RMSE of a fit on the 80% part."""
    if val is None:
        pipe = make()
        assert_no_es(pipe)
        val = rmse(y_val, pipe.fit(X_tr80, y_tr80).predict(X_val))
    RUNS[run_id] = dict(model=model_name, make=make, params=params, cv_mean=cv[0], cv_std=cv[1], val=val, notes=notes)
    LOG_ROWS.append(dict(run_id=run_id, model=model_name, data_version=DATA_VERSION,
                         params_json=json.dumps(params, default=str, sort_keys=True),
                         cv_rmse_mean=round(cv[0], 6), cv_rmse_std=round(cv[1], 6), val_rmse=round(val, 6),
                         test_rmse="", test_mae="", test_r2="", notes=notes))
    say(f"{run_id:<14} cv {cv[0]:.4f} +/- {cv[1]:.4f}  val {val:.4f}")


# ------------------------------------------------------------------ task 1: baseline (test figure computed later)
make_base = lambda: ft.build_pipeline(DummyRegressor(strategy="mean"), freq)
record("baseline_mean", "DummyRegressor(mean)", make_base, {}, cv_rmse(make_base), "predicts the training mean")

# ------------------------------------------------------------------ task 3: linear regression + rank check + kNN
make_lin = lambda: ft.build_pipeline(LinearRegression(), freq, drop_first=True)
record("linreg", "LinearRegression", make_lin, {}, cv_rmse(make_lin), "drop='first' one-hot")
lin_full = make_lin().fit(X_train, y_train)
Xd = lin_full[:-1].transform(X_train)
Xd = Xd.toarray() if hasattr(Xd, "toarray") else Xd
rank = int(np.linalg.matrix_rank(np.column_stack([np.ones(len(Xd)), Xd])))
print(f"design-matrix rank incl. intercept = {rank}; columns + intercept = {Xd.shape[1] + 1}")
assert rank == Xd.shape[1] + 1, "design matrix is rank deficient"

pre_lin = lin_full.named_steps["pre"]
feat_names = list(pre_lin.get_feature_names_out())
ohe = pre_lin.named_transformers_["cat"].named_steps["oh"]
sc = pre_lin.named_transformers_["num"].named_steps["sc"]


def describe_coef(name, coef):
    kind, feat = name.split("__", 1)
    if kind == "num":
        sd = sc.scale_[ft.NUM.index(feat)]
        return (f"+1 standard deviation of {feat} (= {sd:.3g} units) changes the estimate by {coef:+.2f} min "
                f"({coef / sd:+.3f} min per unit), other features held fixed")
    col = next(c for c in ft.CAT if feat.startswith(c + "_"))
    cat = feat[len(col) + 1:]
    base = ohe.categories_[ft.CAT.index(col)][ohe.drop_idx_[ft.CAT.index(col)]]
    return f"{col} = {cat} versus the baseline category {col} = {base}: {coef:+.2f} min"


coefs = lin_full.named_steps["model"].coef_
top3_idx = np.argsort(-np.abs(coefs))[:3]
lin_top3 = pd.DataFrame({"feature": [feat_names[i].split("__", 1)[1] for i in top3_idx],
                         "coefficient": [float(coefs[i]) for i in top3_idx],
                         "meaning": [describe_coef(feat_names[i], coefs[i]) for i in top3_idx]})

knn_rows = []
for k in range(3, 32, 2):
    mk = lambda k=k: ft.build_pipeline(KNeighborsRegressor(n_neighbors=k), freq, drop_first=True)
    m_, s_ = cv_rmse(mk)
    knn_rows.append((k, m_, s_))
knn_tab = pd.DataFrame(knn_rows, columns=["k", "cv_rmse_mean", "cv_rmse_std"])
best_k = int(knn_tab.loc[knn_tab["cv_rmse_mean"].idxmin(), "k"])
mk_knn = lambda: ft.build_pipeline(KNeighborsRegressor(n_neighbors=best_k), freq, drop_first=True)
record(f"knn_k{best_k}", "KNeighborsRegressor", mk_knn, {"n_neighbors": best_k},
       tuple(knn_tab.set_index("k").loc[best_k, ["cv_rmse_mean", "cv_rmse_std"]]), "best k of 3..31 odd by 5-fold CV")

# ------------------------------------------------------------------ task 4: Ridge / Lasso / ElasticNet over a log grid
ALPHAS = np.logspace(-4, 2, 13)
reg_models = {"Ridge": lambda a: Ridge(alpha=a),
              "Lasso": lambda a: Lasso(alpha=a, max_iter=50000, random_state=SEED),
              "ElasticNet": lambda a: ElasticNet(alpha=a, l1_ratio=0.5, max_iter=50000, random_state=SEED)}
reg_grid = {name: [] for name in reg_models}
for name, fac in reg_models.items():
    for a in ALPHAS:
        reg_grid[name].append(cv_rmse(lambda fac=fac, a=a: ft.build_pipeline(fac(a), freq, drop_first=True)))
reg_tab = pd.DataFrame({"alpha": ALPHAS, **{f"{n}_cv_rmse": [r[0] for r in reg_grid[n]] for n in reg_models}})
best_alpha = {}
for name, fac in reg_models.items():
    i = int(np.argmin([r[0] for r in reg_grid[name]]))
    best_alpha[name] = float(ALPHAS[i])
    mk = lambda fac=fac, a=ALPHAS[i]: ft.build_pipeline(fac(a), freq, drop_first=True)
    record(f"{name.lower()}_cv", name, mk, {"alpha": float(ALPHAS[i]), **({"l1_ratio": 0.5} if name == "ElasticNet" else {})},
           reg_grid[name][i], f"alpha chosen by 5-fold CV over {len(ALPHAS)} log-spaced values")
lasso_full = ft.build_pipeline(reg_models["Lasso"](best_alpha["Lasso"]), freq, True).fit(X_train, y_train)
lasso_coef = lasso_full.named_steps["model"].coef_
zeroed = [feat_names[i].split("__", 1)[1] for i in np.flatnonzero(lasso_coef == 0)]
say(f"Lasso alpha {best_alpha['Lasso']:.4g}: {len(zeroed)} zero coefficients")

# ------------------------------------------------------------------ task 5: random forest (OOB) and XGBoost (early stopping)
RF_KW = dict(n_estimators=200, min_samples_leaf=10, n_jobs=-1, random_state=SEED)
rf80 = ft.build_pipeline(RandomForestRegressor(oob_score=True, **RF_KW), freq, drop_first=False).fit(X_tr80, y_tr80)
rf_model = rf80.named_steps["model"]
rf_oob_r2 = float(rf_model.oob_score_)
rf_val_r2 = float(r2_score(y_val, rf80.predict(X_val)))
Xv_t = rf80[:-1].transform(X_val)
rf_names = [n.split("__", 1)[1] for n in rf80.named_steps["pre"].get_feature_names_out()]
imp_impurity = pd.Series(rf_model.feature_importances_, index=rf_names).sort_values(ascending=False)
perm = permutation_importance(rf_model, Xv_t, y_val, n_repeats=5, random_state=SEED, scoring=SCORING)
imp_perm = pd.Series(perm.importances_mean, index=rf_names).sort_values(ascending=False)
top5 = pd.DataFrame({"rank": range(1, 6),
                     "impurity_feature": imp_impurity.index[:5], "impurity_importance": imp_impurity.values[:5],
                     "permutation_feature": imp_perm.index[:5], "permutation_rmse_increase": imp_perm.values[:5]})
say(f"RF OOB R2 {rf_oob_r2:.4f} vs validation R2 {rf_val_r2:.4f}")

# XGBoost with early stopping: ONLY on the validation split, never inside CV or a search
prep = ft.build_pipeline(DummyRegressor(), freq, drop_first=False)[:-1]
Xt_tr, Xt_va = prep.fit_transform(X_tr80, y_tr80), prep.transform(X_val)
xgb_es = XGBRegressor(n_estimators=2000, learning_rate=0.05, max_depth=4, subsample=0.8, colsample_bytree=0.8,
                      early_stopping_rounds=50, eval_metric="rmse", random_state=SEED, n_jobs=-1, tree_method="hist")
xgb_es.fit(Xt_tr, y_tr80, eval_set=[(Xt_va, y_val)], verbose=False)
best_iter = int(xgb_es.best_iteration)
xgb_es_val = rmse(y_val, xgb_es.predict(Xt_va, iteration_range=(0, best_iter + 1)))
XGB_FIXED = dict(n_estimators=best_iter + 1, learning_rate=0.05, max_depth=4, subsample=0.8,
                 colsample_bytree=0.8, random_state=SEED, n_jobs=-1, tree_method="hist")
mk_xes = lambda: ft.build_pipeline(XGBRegressor(**XGB_FIXED), freq, drop_first=False)
record("xgb_es", "XGBRegressor", mk_xes, {k: v for k, v in XGB_FIXED.items() if k not in ("n_jobs", "tree_method")},
       cv_rmse(mk_xes), f"n_estimators = best iteration {best_iter}+1 from early stopping on the validation split; "
       "val_rmse is slightly optimistic (iteration count chosen on that same split)", val=xgb_es_val)

# ------------------------------------------------------------------ task 6: exhaustive grid (random forest) + random search (XGBoost)
rf_base = ft.build_pipeline(RandomForestRegressor(n_estimators=200, n_jobs=-1, random_state=SEED), freq, drop_first=False)
grid = GridSearchCV(rf_base, {"model__max_depth": [8, 12, 16], "model__min_samples_leaf": [10, 20, 30]},
                    cv=CV, scoring=SCORING, refit=False, n_jobs=1).fit(X_train, y_train)
for i, p in enumerate(grid.cv_results_["params"]):
    p = {k.replace("model__", ""): to_py(v) for k, v in p.items()}
    mk = lambda p=p: clone(rf_base).set_params(**{f"model__{k}": v for k, v in p.items()})
    record(f"rf_grid_{i + 1:02d}", "RandomForestRegressor", mk, {**p, "n_estimators": 200},
           (-float(grid.cv_results_["mean_test_score"][i]), float(grid.cv_results_["std_test_score"][i])),
           "exhaustive GridSearchCV (3x3), 5-fold CV")

xgb_base = ft.build_pipeline(XGBRegressor(random_state=SEED, n_jobs=1, tree_method="hist"), freq, drop_first=False)
dist = {"model__n_estimators": randint(150, 600), "model__learning_rate": uniform(0.02, 0.18),
        "model__max_depth": randint(2, 7), "model__subsample": uniform(0.6, 0.4),
        "model__colsample_bytree": uniform(0.5, 0.5), "model__min_child_weight": randint(1, 11),
        "model__reg_lambda": uniform(0.5, 4.5)}
rs = RandomizedSearchCV(xgb_base, dist, n_iter=20, cv=CV, scoring=SCORING, refit=False,
                        random_state=SEED, n_jobs=1).fit(X_train, y_train)
for i, p in enumerate(rs.cv_results_["params"]):
    p = {k.replace("model__", ""): to_py(v) for k, v in p.items()}
    mk = lambda p=p: clone(xgb_base).set_params(**{f"model__{k}": v for k, v in p.items()})
    record(f"xgb_rs_{i + 1:02d}", "XGBRegressor", mk, p,
           (-float(rs.cv_results_["mean_test_score"][i]), float(rs.cv_results_["std_test_score"][i])),
           "RandomizedSearchCV 20 configurations, no early stopping")

# ------------------------------------------------------------------ select ONE model on CV only (test untouched so far)
cands = {k: v for k, v in RUNS.items() if k != "baseline_mean"}
best_id = min(cands, key=lambda k: (cands[k]["cv_mean"], cands[k]["val"]))
best = RUNS[best_id]
say(f"SELECTED {best_id} ({best['model']}) cv {best['cv_mean']:.4f}")

# ------------------------------------------------------------------ test set: used once from here on
final = best["make"]().fit(X_train, y_train)
pred = final.predict(X_test)
t_rmse, t_mae, t_r2 = rmse(y_test, pred), float(mean_absolute_error(y_test, pred)), float(r2_score(y_test, pred))
base_rmse_test = rmse(y_test, np.full(len(y_test), y_train.mean()))        # reporting figure only
rf_test_r2 = float(r2_score(y_test, rf80.predict(X_test)))                 # reporting figure only
target_rmse = 0.7 * base_rmse_test
reduction = 1 - t_rmse / base_rmse_test
meets = bool(t_rmse <= target_rmse)
LOG_ROWS.append(dict(run_id="FINAL", model=best["model"], data_version=DATA_VERSION,
                     params_json=json.dumps(best["params"], default=str, sort_keys=True),
                     cv_rmse_mean=round(best["cv_mean"], 6), cv_rmse_std=round(best["cv_std"], 6),
                     val_rmse=round(best["val"], 6), test_rmse=round(t_rmse, 6), test_mae=round(t_mae, 6),
                     test_r2=round(t_r2, 6), notes=f"chosen run {best_id}; refit on the whole training set"))
say(f"FINAL test RMSE {t_rmse:.4f} (baseline {base_rmse_test:.4f}, reduction {reduction:.1%}, meets 30%: {meets})")

# ------------------------------------------------------------------ write + verify the experiment log
cols = ["run_id", "model", "data_version", "params_json", "cv_rmse_mean", "cv_rmse_std", "val_rmse",
        "test_rmse", "test_mae", "test_r2", "notes"]
with open(LOG_PATH, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=cols)
    w.writeheader()
    w.writerows(LOG_ROWS)
chk = pd.read_csv(LOG_PATH, dtype=str, keep_default_na=False)
assert list(chk.columns) == cols and len(chk) >= 12
assert (chk["run_id"] == "FINAL").sum() == 1
assert (chk.loc[chk.run_id != "FINAL", ["test_rmse", "test_mae", "test_r2"]] == "").all().all()
assert (chk.loc[chk.run_id == "FINAL", ["test_rmse", "test_mae", "test_r2"]] != "").all().all()
assert chk["data_version"].nunique() == 1 and len(chk["data_version"].iloc[0]) == 64
assert not chk["params_json"].str.contains("early_stopping_rounds").any()
print(f"experiment log OK: {len(chk)} rows incl. FINAL")

# ------------------------------------------------------------------ artefact
joblib.dump(final, MODEL_PATH, compress=3)
size_mb = MODEL_PATH.stat().st_size / 1e6
model_sha = sha256(MODEL_PATH)
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
loaded = joblib.load(MODEL_PATH)
assert loaded.steps[0][1].func is ft.build_features and loaded.steps[0][1].kw_args["freq_counts"] == freq
chk5 = X_test.head(5)
assert np.allclose(loaded.predict(chk5), final.predict(chk5), atol=1e-9)
print(f"saved {MODEL_PATH} ({size_mb:.2f} MB), sha256 {model_sha}; reload + 5-row prediction OK")

# ------------------------------------------------------------------ residual and segment analysis (test, reporting)
res = X_test[["city", "weather", "distance_km"]].copy()
res["resid"] = y_test - pred
res["band"] = np.where(res["distance_km"].isna(), "distance missing",
                       pd.cut(res["distance_km"], [0, 3, 6, np.inf], right=False,
                              labels=["short (<3 km)", "medium (3 to <6 km)", "long (>=6 km)"]).astype(object))
res["weather"] = res["weather"].fillna("missing")


def seg(key, order=None):
    g = res.groupby(key)["resid"]
    t = pd.DataFrame({"n": g.size(), "rmse": g.apply(lambda r: float(np.sqrt((r ** 2).mean()))),
                      "resid_mean": g.mean(), "resid_sd": g.std(), "p05": g.quantile(0.05), "p95": g.quantile(0.95)})
    if order:
        t = t.reindex(order)
    return t.reset_index()


overall = pd.DataFrame([[len(res), float(res.resid.mean()), float(res.resid.std()), t_rmse, t_mae]],
                       columns=["n", "resid_mean", "resid_sd", "rmse", "mae"])
by_city, by_weather = seg("city"), seg("weather")
band_order = ["short (<3 km)", "medium (3 to <6 km)", "long (>=6 km)", "distance missing"]
by_band = seg("band", band_order)
sd3 = by_band.set_index("band").loc[band_order[:3], "resid_sd"].tolist()
sd_grows = bool(sd3[0] < sd3[1] < sd3[2])
worst_band = by_band.loc[by_band["rmse"].idxmax()]
worst_city = by_city.loc[by_city["rmse"].idxmax()]
n_missing_dist = int(res["distance_km"].isna().sum())

# ------------------------------------------------------------------ report
leak = pd.DataFrame([
    ["order_id", "excluded", "Identifier with no causal link to delivery time; a flexible model could memorise it."],
    ["customer_id", "excluded", "High-cardinality identifier: memorisation and privacy risk; behaviour is captured by city, payment and so on."],
    ["restaurant_id", "transformed", "Raw id excluded; used only through training-set frequency encoding and the joined restaurant attributes."],
    ["order_ts", "transformed", "Replaced by hour, peak flag and sine/cosine of the hour; the calendar date is not used (no trend to extrapolate)."],
    ["delivery_time_min", "excluded", "The target itself."],
    ["cancelled", "excluded", "An outcome of the order that is unknown when the estimate is shown; cancelled orders also never complete."],
    ["refund_issued", "excluded", "Recorded after the order outcome (leaky on purpose): it reveals whether the order was cancelled."],
    ["prep_time_min", "excluded", "NOT known when the estimate is shown: it is the realised kitchen time. The restaurant's historical avg_prep_min (joined from restaurants.csv) is used instead."],
    ["rider_load", "KEPT", "Known when the estimate is shown: it is the dispatch system's current count of orders already assigned to the rider. Missing values are imputed with the training median."],
    ["is_value_outlier", "excluded", "Part A bookkeeping flag derived from order value; redundant with order_value_inr."],
    ["city, items, order_value_inr, distance_km, weather, payment_mode, promo_used", "kept", "All known at checkout (weather is the observed weather at order time)."],
], columns=["column", "decision", "reason"])
assert not set(ft.FORBIDDEN) & set(ft.FEATURE_COLS)

runs_tab = (pd.DataFrame([{"run_id": k, "model": v["model"], "cv_rmse_mean": v["cv_mean"], "cv_rmse_std": v["cv_std"],
                           "val_rmse": v["val"]} for k, v in RUNS.items()])
              .sort_values("cv_rmse_mean").reset_index(drop=True))
mean_resid_txt = f"{float(res.resid.mean()):+.2f}"

L = []
A = L.append
A("# Part B, Stage 1: delivery-time (ETA) regression\n")
A("All numbers are produced by `scripts/partB_eta.py` (seed 42). The test set was not used to fit, tune, select or stop anything; "
  "it was evaluated once for the single model chosen by cross-validation on the training set.\n")
A("## 1. Problem framing\n")
A("- Business brief: show customers a delivery time they can trust.")
A("- ML problem: supervised **regression**; target `delivery_time_min` (minutes), predicted from information known when the estimate is shown.")
A("- Success metric: **RMSE in minutes** (MAE and R-squared are also reported). Baseline: predict the training-set mean for every order.")
A(f"- Baseline RMSE on the test set (reporting figure, not used for any choice): **{base_rmse_test:.3f} min**.")
A(f"- Success criterion: the final model must reduce test RMSE by at least 30%, i.e. RMSE <= **{target_rmse:.3f} min**.")
A(f"- Result (FINAL row of the experiment log): test RMSE **{t_rmse:.3f} min**, a reduction of **{reduction:.1%}**. "
  f"Criterion met: **{'YES' if meets else 'NO'}**.\n")
A("## 2. Features and leakage register\n")
A("`build_features(df, freq_counts)` (in `src/features.py`) joins restaurant attributes, extracts hour and a peak flag (19 to 21 inclusive), "
  "encodes the hour with sine and cosine, frequency-encodes `restaurant_id` (0 for unseen ids), and adds interactions (`dist_x_rain`, `dist_x_peak`) "
  "and a binned feature (`dist_band`: short < 3 km, medium 3 to < 6 km, long >= 6 km, or `missing`). "
  "It is the first step of every saved pipeline (`FunctionTransformer(build_features, kw_args={'freq_counts': ...})`), followed by a column transformer "
  "(median imputation + scaling for numbers, mode imputation + one-hot with unknown categories ignored for categories), all fitted on training data only. "
  "`freq_counts` is computed once on the whole training set; it uses no target, so this leaks nothing.\n")
A(md(leak))
A(f"\nLinear-family models use `OneHotEncoder(drop=\"first\")`. Design matrix incl. intercept: rank **{rank}** for **{Xd.shape[1] + 1}** columns "
  f"(`X.shape[1] + 1`), so it has full column rank. Tree models use the full one-hot encoding.\n")
A("## 3. Linear regression and k-nearest neighbours\n")
A("Mean 5-fold CV RMSE (shuffle, seed 42) on the training set for each k:\n")
A(md(knn_tab))
A(f"\nBest k = **{best_k}**. Linear regression CV RMSE = {RUNS['linreg']['cv_mean']:.4f} min.\n")
A("Three largest linear-regression coefficients (numeric features are standardised, so their coefficients are minutes per standard deviation; "
  "a dummy coefficient is a difference from its named baseline category, not an absolute effect):\n")
A(md(lin_top3))
A("\nCaution: `distance_km`, `dist_x_rain`, `dist_x_peak` and the distance bands overlap, so the distance effect is shared between them.\n")
A("## 4. Regularisation (Ridge, Lasso, ElasticNet with l1_ratio 0.5)\n")
A(f"Mean 5-fold CV RMSE over {len(ALPHAS)} log-spaced penalty strengths:\n")
A(md(reg_tab))
A("\n" + md(pd.DataFrame([[n, best_alpha[n]] for n in reg_models], columns=["model", "chosen alpha"])))
A(f"\nLasso at its chosen alpha sets **{len(zeroed)}** coefficients exactly to zero out of {len(lasso_coef)}: "
  f"{', '.join(zeroed) if zeroed else 'none'}. (A zeroed dummy means that category is no different from its baseline category.)\n")
A("Why Lasso can do this and Ridge cannot: the L1 penalty (sum of absolute values) has a corner at zero, so the optimum can sit exactly on zero for weak features; "
  "the L2 penalty (sum of squares) is smooth and only shrinks coefficients towards zero without reaching it.\n")
A("## 5. Tree ensembles\n")
A(f"Random forest (200 trees, min_samples_leaf 10, out-of-bag scoring) on the 80% part of the training set; XGBoost with early stopping on the 20% ETA validation split.\n")
A(md(pd.DataFrame([["out-of-bag R-squared (80% part)", rf_oob_r2], ["R-squared on the 20% validation split", rf_val_r2],
                   ["R-squared on the test set (reporting figure only)", rf_test_r2]], columns=["measure", "value"])))
A(f"\nOut-of-bag and validation R-squared agree to within {abs(rf_oob_r2 - rf_val_r2):.4f}, so OOB is a reliable internal estimate here. "
  f"XGBoost best iteration: **{best_iter}** (validation RMSE {xgb_es_val:.4f} min).\n")
A("Top five random-forest features by two methods (permutation importance is the RMSE increase when a feature is shuffled on the validation split):\n")
A(md(top5))
A("\nThey can disagree because impurity importance is computed on training data and favours features with many split points, "
  "while permutation importance measures the real loss in held-out accuracy and splits credit differently between correlated features.\n")
A("## 6. Validation protocol, tuning and experiment log\n")
A("Selection used only 5-fold CV on the training set (`cv_rmse_*`). `val_rmse` is the RMSE on the 20% ETA validation split for a fit on the other 80%. "
  "Exhaustive grid search: random forest (3x3). Randomised search: XGBoost (20 sampled configurations). "
  "No estimator inside a CV or a search has `early_stopping_rounds`. Every configuration of both searches is logged; for k, Ridge, Lasso and ElasticNet the best value of each sweep is logged and the full sweeps are in sections 3 and 4.\n")
A(md(runs_tab.head(12)))
A(f"\n(Top 12 of {len(runs_tab)} non-FINAL runs by CV RMSE; the full table is `experiments/experiment_log.csv`, "
  f"data_version = SHA-256 of `data/train.csv` = `{DATA_VERSION}`.)\n")
A(f"Chosen model: **{best_id}** ({best['model']}), params `{json.dumps(best['params'], default=str, sort_keys=True)}`, "
  f"CV RMSE {best['cv_mean']:.4f}, validation RMSE {best['val']:.4f}. Refit on the whole training set and evaluated once on the test set:\n")
A(md(pd.DataFrame([["RMSE (min)", t_rmse], ["MAE (min)", t_mae], ["R-squared", t_r2],
                   ["baseline RMSE (min)", base_rmse_test], ["reduction vs baseline", f"{reduction:.1%}"]], columns=["FINAL (test)", "value"])))
A("\n## 7. Residual and segment analysis (test set; residual = actual - predicted)\n")
A(md(overall))
A("\nBy city:\n")
A(md(by_city))
A("\nBy distance band (cut points 3 km and 6 km; the rows with missing distance_km are in no band and shown separately):\n")
A(md(by_band))
A(f"\n({n_missing_dist} test orders have a missing distance_km.)\n")
A("By weather (extra):\n")
A(md(by_weather))
A(f"\n- Does the error spread grow with distance? Residual standard deviation for short, medium and long trips is {sd3[0]:.2f}, {sd3[1]:.2f} and {sd3[2]:.2f} min: "
  f"**{'yes, it widens' if sd_grows else 'no, it does not widen monotonically'}**.")
A("- Presentation: show a range instead of one number for longer trips. For example, the 5th to 95th percentile of residuals per band "
  "(columns p05 and p95 above) gives an empirical 90% window around the point estimate.")
A(f"- Business language: a typical estimate is off by about **{t_mae:.1f} minutes** (MAE); RMSE is {t_rmse:.1f} minutes, and the average bias is {mean_resid_txt} minutes.")
A(f"- Limitations: the model is least reliable for **{worst_band['band']}** (RMSE {worst_band['rmse']:.2f} min) and, among cities, for "
  f"**{worst_city['city']}** (RMSE {worst_city['rmse']:.2f} min). It uses the restaurant's average prep time, not the realised one, "
  "so a slow kitchen on a given day cannot be seen, and it was trained on four months of synthetic data.\n")
A("## 8. Artefact\n")
A(md(pd.DataFrame([["file", str(MODEL_PATH)], ["size (MB)", f"{size_mb:.2f}"], ["sha256", model_sha],
                   ["reload + prediction on 5 test rows", "matches the in-memory model within 1e-9"]], columns=["item", "value"])))
A("\n**Security:** a joblib/pickle file can run arbitrary code when loaded. Never load a model file from an untrusted source; load only files you built yourself or can verify against this hash.\n")
notes = Path("reports/partB_eta_my_analysis.md")
if notes.exists():
    A("## 9. My analysis\n")
    A(notes.read_text(encoding="utf-8"))
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"report written: {REPORT}")



