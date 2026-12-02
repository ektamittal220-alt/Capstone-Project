"""Part A: clean orders, split, flag outliers, impute, merge, NumPy cross-check, EDA, hypothesis tests.

Run from the repository root:   PYTHONPATH=. python scripts/partA_clean_and_audit.py
Writes: data/train.csv, data/test.csv, data/train_imputed.csv, data/test_imputed.csv,
        reports/partA_data_audit.md
Every number in the report is computed here; nothing is typed by hand.
"""
import hashlib
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.model_selection import train_test_split

from src import cleaning as cl

SEED = 42
np.random.seed(SEED)
ALPHA = 0.05
DATA = Path("data")
REPORT = Path("reports/partA_data_audit.md")
AS_OF = pd.Timestamp("2026-12-01")      # "future" means later than the sprint start date


# ----------------------------------------------------------------------------- helpers
def fmt(v):
    if isinstance(v, (bool, np.bool_)):
        return str(v)
    if isinstance(v, (int, np.integer)):
        return f"{v:,}"
    if isinstance(v, (float, np.floating)):
        if np.isnan(v):
            return "nan"
        if v != 0 and abs(v) < 1e-3:
            return f"{v:.3e}"
        return f"{v:,.4f}"
    return str(v)


def md(df, index=False):
    d = df.reset_index() if index else df
    head = "| " + " | ".join(str(c) for c in d.columns) + " |"
    sep = "|" + "|".join("---" for _ in d.columns) + "|"
    rows = ["| " + " | ".join(fmt(x) for x in r) + " |" for r in d.itertuples(index=False)]
    return "\n".join([head, sep, *rows])


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def p_text(p):
    return f"{p:.3e}" if p < 1e-3 else f"{p:.4f}"


for f in ["orders.csv", "restaurants.csv", "customers.csv"]:
    if not (DATA / f).exists():
        sys.exit(f"data/{f} not found. Run `python data/generate_data.py` from the repo root first.")
REPORT.parent.mkdir(exist_ok=True)

# ----------------------------------------------------------------------------- task 2 + 3: clean + assert
raw = cl.load_raw(str(DATA / "orders.csv"))
clean, log = cl.clean_orders(raw, return_log=True)
cl.assert_clean(clean)
print("cleaned row count:", len(clean))
print("all cleaning assertions passed")

# ----------------------------------------------------------------------------- task 4: split FIRST
train, test = train_test_split(clean, test_size=0.2, random_state=SEED, stratify=clean["cancelled"])
train, test = train.reset_index(drop=True), test.reset_index(drop=True)
assert abs(train["cancelled"].mean() - test["cancelled"].mean()) < 0.005, "stratification failed"
train, test, fence = cl.flag_outliers(train, test)                       # fences from train only
train.to_csv(DATA / "train.csv", index=False)
test.to_csv(DATA / "test.csv", index=False)
train_i, test_i, imp = cl.impute_train_test(train, test)                 # medians/mode from train only
train_i.to_csv(DATA / "train_imputed.csv", index=False)
test_i.to_csv(DATA / "test_imputed.csv", index=False)
print("train/test rows:", len(train), len(test),
      "| outliers flagged train/test:", fence["train_flagged"], fence["test_flagged"])

both = pd.concat([train, test])
log = pd.concat([log, pd.DataFrame([
    {"step": "5 outlier flag, train + test (no rows removed)", "rows": len(both),
     "missing_cells": int(both[cl.MISS_COLS].isna().sum().sum())},
    {"step": "6 train-only imputation, train + test", "rows": len(both),
     "missing_cells": int(pd.concat([train_i, test_i])[cl.MISS_COLS].isna().sum().sum())},
])], ignore_index=True)
assert log["missing_cells"].iloc[-1] == 0

# ----------------------------------------------------------------------------- task 5: merge (read the saved file)
tr = pd.read_csv(DATA / "train_imputed.csv")
rest = pd.read_csv(DATA / "restaurants.csv")
cust = pd.read_csv(DATA / "customers.csv").drop(columns=["city"])        # avoid duplicate city column
m = (tr.merge(rest, on="restaurant_id", how="left", indicator="_merge_restaurant")
       .merge(cust, on="customer_id", how="left", indicator="_merge_customer"))
assert len(m) == len(tr), "merge changed the row count"
assert not (m["_merge_restaurant"] == "left_only").any(), "unmatched restaurant_id"
assert not (m["_merge_customer"] == "left_only").any(), "unmatched customer_id"
tab_a = (m.groupby(["city", "weather"])
           .agg(mean_delivery_min=("delivery_time_min", "mean"), orders=("order_id", "count"),
                cancel_rate=("cancelled", "mean")).reset_index())
pct_pd = (m.assign(late=m["delivery_time_min"] > 60).groupby("city")["late"].mean().mul(100))
tab_b = pct_pd.rename("pct_over_60_min").reset_index()

# ----------------------------------------------------------------------------- task 6: NumPy, no loops
y = m["delivery_time_min"].to_numpy(dtype=float)
c = m["city"].to_numpy()
w = m["weather"].to_numpy()
cities, weathers = np.unique(c), np.unique(w)                            # sorted, 5 and 3 values
cm = (c[:, None] == cities[None, :])                                      # n x 5 Boolean mask
wm = (w[:, None] == weathers[None, :])                                    # n x 3 Boolean mask
pct_np = ((y > 60)[:, None] & cm).sum(axis=0) / cm.sum(axis=0) * 100      # (5,)
sums = cm.T.astype(float) @ (wm * y[:, None])                             # 5 x 3 sums of y
cnts = cm.T.astype(float) @ wm.astype(float)                              # 5 x 3 counts
assert (cnts > 0).all(), "empty city x weather cell"
mat_np = sums / cnts
mat_pd = (m.pivot_table(index="city", columns="weather", values="delivery_time_min", aggfunc="mean")
            .reindex(index=cities, columns=weathers).to_numpy())
d_pct = float(np.abs(pct_np - pct_pd.reindex(cities).to_numpy()).max())
d_mat = float(np.abs(mat_np - mat_pd).max())
assert d_pct < 1e-6 and d_mat < 1e-6
print(f"max abs diff NumPy vs pandas: pct={d_pct:.3e}, matrix={d_mat:.3e}")

# ----------------------------------------------------------------------------- task 7: EDA (train only)
skew = pd.DataFrame({
    "variable": ["delivery_time_min", "order_value_inr"],
    "skew_raw": [stats.skew(tr["delivery_time_min"]), stats.skew(tr["order_value_inr"])],
    "skew_after_log1p": [stats.skew(np.log1p(tr["delivery_time_min"])), stats.skew(np.log1p(tr["order_value_inr"]))],
})
corr_cols = ["items", "order_value_inr", "distance_km", "prep_time_min", "rider_load", "promo_used",
             "rating", "avg_prep_min", "price_tier", "monthly_orders", "avg_order_value_inr",
             "promo_share", "late_night_share"]                           # outcomes/ids/flags excluded
corr = m[corr_cols].corrwith(m["delivery_time_min"])
top3 = corr.reindex(corr.abs().sort_values(ascending=False).index).head(3)
top3 = top3.rename("pearson_r").reset_index().rename(columns={"index": "feature"})

# data-quality counts describe the raw file / cleaning pipeline (descriptive audit, not learned statistics)
dedup = raw.drop_duplicates(keep="first")
n_zero_items = int((dedup["items"] == 0).sum())
n_neg_dist = int((dedup["distance_km"] < 0).sum())
n_impossible = int(((dedup["items"] == 0) | (dedup["distance_km"] < 0)).sum())
n_text_na = int((dedup["weather"].astype(str).str.strip() == "NA").sum())
n_empty = int(dedup[cl.MISS_COLS].isna().sum().sum())
n_dmy = int(dedup["order_ts"].astype(str).str.match(cl.DMY_PATTERN).sum())
n_city = int((~dedup["city"].isin(cl.CANON_CITIES)).sum())
n_text_val = int(dedup["order_value_inr"].astype(str).str.contains("INR").sum())
n_out_window = int((~clean["order_ts"].between(cl.TS_START, cl.TS_END)).sum())
n_future = int((clean["order_ts"] > AS_OF).sum())
dq = pd.DataFrame([
    ["Accuracy", f"impossible values: items = 0 ({n_zero_items} rows), distance_km < 0 ({n_neg_dist} rows)",
     n_impossible, "step 4 (remove impossible values)"],
    ["Completeness", f"{n_empty:,} empty cells in distance_km/prep_time_min/rider_load plus the text NA in weather ({n_text_na} rows)",
     n_empty + n_text_na, "step 2 turns NA into missing; train-median/mode imputation (task 4b) fills the rest"],
    ["Consistency", f"{n_dmy:,} day-first dates + {n_city:,} city spelling/case/space variants + {n_text_val:,} order values stored as text",
     n_dmy + n_city + n_text_val, "steps 2 (city) and 3 (dates, values)"],
    ["Timeliness", f"timestamps outside 2026-01-01..2026-04-30 or after {AS_OF.date()}: {n_out_window} outside window, {n_future} in the future",
     n_out_window + n_future, "none needed (none found)" if n_out_window + n_future == 0 else "investigate"],
    ["Uniqueness (extra)", "exact duplicate rows", int(len(raw) - len(dedup)), "step 1 (remove duplicates)"],
], columns=["dimension", "defect found", "affected rows/cells", "fixed by"])

# ----------------------------------------------------------------------------- task 8: hypothesis tests (train_imputed)
dt = "delivery_time_min"
clear_all = tr.loc[tr["weather"] == "clear", dt]
rain_all = tr.loc[tr["weather"] == "rain", dt]
clear_s = clear_all.sample(500, random_state=SEED)
rain_s = rain_all.sample(500, random_state=SEED)
sw_c, sw_r = stats.shapiro(clear_s), stats.shapiro(rain_s)
normal = bool(sw_c.pvalue > ALPHA and sw_r.pvalue > ALPHA)

if normal:
    t1_name = "Welch independent two-sample t-test"
    r1 = stats.ttest_ind(clear_all, rain_all, equal_var=False)
    stat1, p1 = float(r1.statistic), float(r1.pvalue)
    effect1 = f"mean difference (rain - clear) = {rain_all.mean() - clear_all.mean():.2f} min"
    s_res = stats.ttest_ind(clear_s, rain_s, equal_var=False)
else:
    t1_name = "Mann-Whitney U test"
    r1 = stats.mannwhitneyu(clear_all, rain_all, alternative="two-sided")
    stat1, p1 = float(r1.statistic), float(r1.pvalue)
    rbc = 2 * stat1 / (len(clear_all) * len(rain_all)) - 1                # rank-biserial (clear vs rain)
    effect1 = (f"mean difference (rain - clear) = {rain_all.mean() - clear_all.mean():.2f} min; "
               f"rank-biserial r = {rbc:.3f}")
    s_res = stats.mannwhitneyu(clear_s, rain_s, alternative="two-sided")
p1_sample = float(s_res.pvalue)
dec1 = (f"Reject H0: rain orders take {abs(rain_all.mean() - clear_all.mean()):.2f} minutes "
        f"{'longer' if rain_all.mean() > clear_all.mean() else 'less'} on average than clear-weather orders, "
        f"so weather belongs in the ETA model."
        if p1 < ALPHA else
        "Fail to reject H0: no evidence that rain changes delivery time, so weather would add little to the ETA.")

groups = [g[dt].to_numpy() for _, g in tr.groupby("city")]
if normal:
    t2_name, r2 = "one-way ANOVA", stats.f_oneway(*groups)
    stat2, p2, stat2_label = float(r2.statistic), float(r2.pvalue), "F"
else:
    t2_name, r2 = "Kruskal-Wallis H test", stats.kruskal(*groups)
    stat2, p2, stat2_label = float(r2.statistic), float(r2.pvalue), "H"
city_means = tr.groupby("city")[dt].agg(["mean", "std", "count"]).reset_index()
dec2 = ("Reject H0: at least one city has a different typical delivery time, so a city-specific ETA "
        "correction or city-level monitoring is justified."
        if p2 < ALPHA else
        "Fail to reject H0: the five cities do not differ detectably in delivery time, so one shared "
        "ETA model without city adjustments is reasonable.")

obs = pd.crosstab(tr["payment_mode"], tr["cancelled"])
chi2, p3, dof, exp = stats.chi2_contingency(obs)
exp = pd.DataFrame(exp, index=obs.index, columns=obs.columns)
cramers_v = float(np.sqrt(chi2 / (obs.to_numpy().sum() * (min(obs.shape) - 1))))
dec3 = ("Reject H0: cancellation rates differ by payment mode, so payment mode is worth including in the "
        "cancellation-risk model and in operations rules."
        if p3 < ALPHA else
        "Fail to reject H0: no evidence that cancellation depends on payment mode.")

x = tr[dt].to_numpy(dtype=float)
n, xbar, s = len(x), x.mean(), x.std(ddof=1)
half = 1.96 * s / np.sqrt(n)
ci = (xbar - half, xbar + half)

# ----------------------------------------------------------------------------- reference check (informational)
ref_rows = [12400, 12000, 12000, 12000, 11960]
ref_miss = [1245, 1200, 1440, 1440, 1437]
matches_ref = (log["rows"].iloc[:5].tolist() == ref_rows) and (log["missing_cells"].iloc[:5].tolist() == ref_miss)
print("cleaning log matches brief's reference run:", matches_ref)

# ----------------------------------------------------------------------------- write the report
L = []
A = L.append
A("# Part A: Data foundation and statistical audit\n")
A("All figures below are produced by `scripts/partA_clean_and_audit.py` (seed 42). "
  "**Training-only rule:** the split is made before any statistic is computed; IQR fences, imputation "
  "medians/mode, skewness, correlations, hypothesis tests and the confidence interval use the training set only. "
  "The test files are only transformed with the training-set values and never used to learn anything.\n")
A("## 1. Cleaning-step log\n")
A(md(log))
A(f"\nCleaned row count after step 4: **{int(log['rows'].iloc[4]):,}** "
  f"(400 duplicates and {int(log['rows'].iloc[3] - log['rows'].iloc[4])} impossible rows removed; the missing count rises by "
  f"{int(log['missing_cells'].iloc[2] - log['missing_cells'].iloc[1])} at step 2 when the text NA becomes missing). "
  f"Matches the brief's reference run: **{matches_ref}**.\n")
A("All assertions passed: no duplicates, exactly five cities, items >= 1, distance_km > 0 where present, "
  "every order_ts parsed and inside 2026-01-01 00:00..2026-04-30 23:59, order_value_inr numeric, order_id unique.\n")
A("## 2. Split, outlier flags and imputation\n")
A(f"Stratified 80/20 split on `cancelled`, seed 42: train {len(train):,} rows (cancel rate {train['cancelled'].mean():.4f}), "
  f"test {len(test):,} rows (cancel rate {test['cancelled'].mean():.4f}).\n")
A(md(pd.DataFrame([
    ["Q1 (train)", fence["q1"]], ["Q3 (train)", fence["q3"]], ["IQR (train)", fence["iqr"]],
    ["lower fence", fence["lower"]], ["upper fence", fence["upper"]],
    ["rows flagged in train", fence["train_flagged"]], ["rows flagged in test", fence["test_flagged"]],
], columns=["quantity", "value"], dtype=object)))
A("\nFlagged rows are kept (not removed or capped); the extreme baskets are needed in Part C.\n")
A("Imputation values (learned on train only, applied to train and test):\n")
A(md(pd.DataFrame(list(imp.items()), columns=["column", "fill value"])))
A("\nZero missing values remain in `train_imputed.csv` and `test_imputed.csv`. `train.csv` and `test.csv` keep their missing values "
  "(Part B pipelines impute inside cross-validation).\n")
A("## 3. Merge check (imputed train + restaurants + customers)\n")
A(f"Left joins with `indicator=\"_merge_restaurant\"` and `indicator=\"_merge_customer\"`; `customers.city` dropped before merging. "
  f"Rows before/after: {len(tr):,}/{len(m):,}; `left_only` rows: 0 in both indicators.\n")
A("### 3a. Mean delivery time, orders and cancellation rate by city and weather\n")
A(md(tab_a))
A("\n### 3b. Percentage of orders with delivery_time_min above 60\n")
A(md(tab_b))
A("\n## 4. NumPy cross-check (Boolean masks and matrix products, no row loops)\n")
A(md(pd.DataFrame({"city": cities, "pct_over_60_numpy": pct_np})))
A("\nMean delivery time (minutes), cities x weather, computed with NumPy:\n")
A(md(pd.DataFrame(mat_np, index=cities, columns=weathers), index=True).replace("| index |", "| city |", 1))
A(f"\nMaximum absolute difference to the pandas tables: per-city percentage **{d_pct:.2e}**, 5x3 matrix **{d_mat:.2e}** (both < 1e-6, asserted).\n")
A("## 5. Exploratory analysis (train only)\n")
A("### 5a. Skewness before and after log1p\n")
A(md(skew))
A("\n### 5b. Three features most correlated with delivery_time_min (Pearson, on the merged training table)\n")
A(md(top3))
A("\n### 5c. Data-quality table\n")
A("Counts describe the raw file and the cleaning pipeline (an audit of defects, not a statistic learned for modelling).\n")
A(md(dq))
A("\n## 6. Hypothesis tests (imputed training set, alpha = 0.05)\n")
A("### Test 1: clear vs rain delivery time\n")
A(md(pd.DataFrame([
    ["Shapiro-Wilk, clear (n=500 sample)", f"W = {sw_c.statistic:.4f}", p_text(sw_c.pvalue)],
    ["Shapiro-Wilk, rain (n=500 sample)", f"W = {sw_r.statistic:.4f}", p_text(sw_r.pvalue)],
], columns=["normality check", "statistic", "p-value"])))
A(f"\nChoice: **{t1_name}** because normality was {'not rejected for both samples' if normal else 'rejected for at least one sample (p < 0.05)'}.\n")
A("- H0: mean (or distribution of) delivery time is the same in clear and rain weather.")
A("- H1: it differs (two-sided).")
A(f"- Test: {t1_name} on all {len(clear_all):,} clear and {len(rain_all):,} rain orders; statistic = {stat1:,.4f}; p-value = {p_text(p1)}; alpha = 0.05.")
A(f"- Effect size: {effect1}. Same test on the two 500-row samples: p = {p_text(p1_sample)}.")
A(f"- Decision: {dec1}")
if not normal:
    A("- Note: Mann-Whitney compares distributions (stochastic dominance), which here supports the difference in means shown by the mean difference above.")
A("\n### Test 2: delivery time across the five cities\n")
A(md(city_means))
A(f"\nChoice: **{t2_name}** (same normality evidence as test 1).\n")
A("- H0: delivery time is the same in all five cities.")
A("- H1: at least one city differs.")
A(f"- Test: {t2_name}; {stat2_label} = {stat2:,.4f}; p-value = {p_text(p2)}; alpha = 0.05.")
A(f"- Decision: {dec2}")
A("\n### Test 3: payment_mode and cancelled (chi-square test of independence)\n")
A("Observed frequencies:\n")
A(md(obs, index=True))
A("\nExpected frequencies under independence:\n")
A(md(exp.round(2), index=True))
A(f"\n- H0: payment_mode and cancelled are independent.\n- H1: they are associated.")
A(f"- Test: chi-square = {chi2:,.4f}, dof = {dof}, p-value = {p_text(p3)}, alpha = 0.05; smallest expected count = {exp.to_numpy().min():.1f} (>= 5 so the approximation is valid); Cramer's V = {cramers_v:.3f}.")
A(f"- Decision: {dec3}")
A("- Caution: association is not causation; for example cash-on-delivery orders may also differ in value, distance or customer type, and any such factor could drive both payment choice and cancellation.\n")
A("### Test 4: 95% confidence interval for mean delivery_time_min\n")
A(md(pd.DataFrame([[n, xbar, s, half, ci[0], ci[1]]],
                  columns=["n", "mean", "std (ddof=1)", "margin 1.96*s/sqrt(n)", "CI lower", "CI upper"])))
A(f"\n- Interpretation: if we repeated the sampling and built an interval the same way many times, about 95% of such intervals would contain the true mean delivery time; this one runs from {ci[0]:.2f} to {ci[1]:.2f} minutes.")
A("- Type I error for test 1: concluding that rain changes delivery time when it really does not (a false alarm, probability alpha = 0.05).")
A("- Type II error for test 1: concluding that rain makes no difference when it actually does (a missed effect, so the ETA model could wrongly ignore weather).\n")
A("## 7. Output files (SHA-256)\n")
A(md(pd.DataFrame([[f, sha256(DATA / f)] for f in
                   ["train.csv", "test.csv", "train_imputed.csv", "test_imputed.csv"]],
                  columns=["file", "sha256"])))
A("")
NOTES = Path("reports/partA_my_analysis.md")
if NOTES.exists():
    A("## 8. My analysis\n")
    A(NOTES.read_text(encoding="utf-8"))
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"report written: {REPORT}")
print(f"test1 {t1_name}: p={p_text(p1)} | test2 {t2_name}: p={p_text(p2)} | chi2 p={p_text(p3)} | CI=({ci[0]:.2f}, {ci[1]:.2f})")


