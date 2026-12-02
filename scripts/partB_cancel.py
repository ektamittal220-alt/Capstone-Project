"""Part B, Stage 2: cancellation-risk classifier for a rare event.

Run from the repository root:   PYTHONPATH=. python scripts/partB_cancel.py
Writes: models/cancel_pipeline.joblib, models/cancel_threshold.json,
        experiments/cancel_threshold_sweep.csv, reports/partB_cancel_risk.md
Protocol: model selection uses stratified 5-fold CV on the training set only; the threshold is chosen on
training out-of-fold probabilities only; the test set is used only to report figures after those choices.
"""
import json
import sys
import time
import warnings
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import joblib
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, average_precision_score, confusion_matrix, f1_score, make_scorer,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_predict, cross_validate
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier, export_text
from xgboost import XGBClassifier

from src import costs, features as ft
from src.reporting import md, sha256

warnings.filterwarnings("ignore", category=ConvergenceWarning)
SEED = 42
np.random.seed(SEED)
T0 = time.time()
MODEL_PATH, THR_PATH = Path("models/cancel_pipeline.joblib"), Path("models/cancel_threshold.json")
SWEEP_PATH, REPORT = Path("experiments/cancel_threshold_sweep.csv"), Path("reports/partB_cancel_risk.md")
for p in (MODEL_PATH.parent, SWEEP_PATH.parent, REPORT.parent):
    p.mkdir(exist_ok=True)
for f in ("train.csv", "test.csv", "restaurants.csv"):
    if not (Path("data") / f).exists():
        sys.exit(f"data/{f} missing: run data/generate_data.py and scripts/partA_clean_and_audit.py first")


def say(msg):
    print(f"[{time.time() - T0:6.0f}s] {msg}", flush=True)


# ------------------------------------------------------------------ data (leak-free inputs only)
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
freq = {int(k): int(v) for k, v in train["restaurant_id"].value_counts().items()}   # no target used
LEAK = ["refund_issued", "delivery_time_min"]
X_train, y_train = train.drop(columns=["cancelled"] + LEAK), train["cancelled"].to_numpy(dtype=int)
X_test, y_test = test.drop(columns=["cancelled"] + LEAK), test["cancelled"].to_numpy(dtype=int)
assert not set(ft.FORBIDDEN) & set(ft.FEATURE_COLS)
SKF = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
spw = float((y_train == 0).sum() / (y_train == 1).sum())
XGB_KW = dict(n_estimators=200, learning_rate=0.05, max_depth=3, subsample=0.8, colsample_bytree=0.8,
              min_child_weight=5, scale_pos_weight=spw, eval_metric="logloss", random_state=SEED,
              n_jobs=-1, tree_method="hist")
LR_KW = dict(max_iter=2000)

# ------------------------------------------------------------------ task 1: framing and imbalance diagnostics
pos_tr, pos_te = float(y_train.mean()), float(y_test.mean())
dummy = DummyClassifier(strategy="most_frequent").fit(X_train, y_train)
dummy_acc_tr, dummy_acc_te = accuracy_score(y_train, dummy.predict(X_train)), accuracy_score(y_test, dummy.predict(X_test))
ap_noskill = float(average_precision_score(y_test, np.zeros(len(y_test))))
assert abs(ap_noskill - pos_te) < 1e-9, "no-skill PR-AUC should equal the positive rate"
counts = pd.DataFrame([["train", len(y_train), int((y_train == 1).sum()), int((y_train == 0).sum()), pos_tr],
                       ["test", len(y_test), int((y_test == 1).sum()), int((y_test == 0).sum()), pos_te]],
                      columns=["set", "orders", "cancelled (1)", "completed (0)", "positive rate"])
say(f"positives train {int(y_train.sum())}/{len(y_train)}, test {int(y_test.sum())}/{len(y_test)}; dummy acc test {dummy_acc_te:.4f}")

# ------------------------------------------------------------------ task 2: leakage demonstration (reporting figure)
prep_leak = ft.build_pipeline(LogisticRegression(**LR_KW), freq, True)[:-1].fit(X_train)
scaler = StandardScaler().fit(train[LEAK])
Z_tr = np.hstack([prep_leak.transform(X_train), scaler.transform(train[LEAK])])
Z_te = np.hstack([prep_leak.transform(X_test), scaler.transform(test[LEAK])])
lr_leak = LogisticRegression(**LR_KW).fit(Z_tr, y_train)
auc_leak = float(roc_auc_score(y_test, lr_leak.predict_proba(Z_te)[:, 1]))
say(f"LEAKY logistic regression test ROC-AUC {auc_leak:.4f}")


# ------------------------------------------------------------------ helpers
def eval_at(y, proba, thr=0.5):
    pred = (np.asarray(proba) >= thr).astype(int)
    tn, fp, fn, tp = costs.confusion_counts(y, pred)
    p, r, f = costs.prf_by_hand(tp, fp, fn)
    return dict(tn=tn, fp=fp, fn=fn, tp=tp, precision=p, recall=r, f1=f, flagged_per_1000=(tp + fp) / len(y) * 1000,
                cost_per_1000=costs.cost_per_1000(y, pred))


def cm_table(m):
    return pd.DataFrame([[m["tn"], m["fp"]], [m["fn"], m["tp"]]], index=["actual completed", "actual cancelled"],
                        columns=["predicted completed", "predicted cancelled"]).rename_axis("").reset_index()


# ------------------------------------------------------------------ task 3: logistic regression, default and class-weighted
lr_def = ft.build_pipeline(LogisticRegression(**LR_KW), freq, True).fit(X_train, y_train)
lr_bal = ft.build_pipeline(LogisticRegression(class_weight="balanced", **LR_KW), freq, True).fit(X_train, y_train)
pr_def, pr_bal = lr_def.predict_proba(X_test)[:, 1], lr_bal.predict_proba(X_test)[:, 1]
m_def, m_bal = eval_at(y_test, pr_def), eval_at(y_test, pr_bal)
# verify by hand against the library (default threshold 0.5)
pred_def = (pr_def >= 0.5).astype(int)
assert (confusion_matrix(y_test, pred_def).ravel() == np.array([m_def["tn"], m_def["fp"], m_def["fn"], m_def["tp"]])).all()
for name, lib in (("precision", precision_score(y_test, pred_def, zero_division=0)),
                  ("recall", recall_score(y_test, pred_def)), ("f1", f1_score(y_test, pred_def, zero_division=0))):
    assert abs(m_def[name] - lib) < 1e-12, f"hand-computed {name} differs from the library"
print("hand-computed precision, recall, F1 equal the library values:",
      {k: round(m_def[k], 6) for k in ("precision", "recall", "f1")})
# five orders ranked by predicted probability that straddle the 0.5 cut-off (top, middle of the flagged group,
# last flagged, first not flagged, and one further down)
n_flag = int((pr_def >= 0.5).sum())
ranks = sorted({r for r in (0, n_flag // 2, max(n_flag - 1, 0), n_flag, n_flag + 20) if r < len(pr_def)})
five_idx = np.argsort(-pr_def)[ranks]
five = pd.DataFrame({"rank by probability": [r + 1 for r in ranks], "order_id": test["order_id"].to_numpy()[five_idx],
                     "predicted_probability": pr_def[five_idx], "class_at_0.5": pred_def[five_idx],
                     "actual_cancelled": y_test[five_idx]})
five_missed = int(((five["class_at_0.5"] == 0) & (five["actual_cancelled"] == 1)).sum())
auc_leakfree_te = float(roc_auc_score(y_test, pr_def))        # reporting figure

# ------------------------------------------------------------------ task 4: five approaches, same stratified folds
def make_smote_lr():
    base = ft.build_pipeline(LogisticRegression(**LR_KW), freq, True)
    return ImbPipeline([("fe", base.named_steps["fe"]), ("pre", base.named_steps["pre"]),
                        ("smote", SMOTE(random_state=SEED)), ("model", LogisticRegression(**LR_KW))])


approaches = {
    "a) LogReg, default": lambda: ft.build_pipeline(LogisticRegression(**LR_KW), freq, True),
    "b) LogReg, class_weight=balanced": lambda: ft.build_pipeline(LogisticRegression(class_weight="balanced", **LR_KW), freq, True),
    "c) LogReg + SMOTE inside each training fold": make_smote_lr,
    "d) RandomForest, class_weight=balanced": lambda: ft.build_pipeline(
        RandomForestClassifier(n_estimators=200, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=SEED), freq, False),
    "e) XGBoost, scale_pos_weight=neg/pos": lambda: ft.build_pipeline(XGBClassifier(**XGB_KW), freq, False),
}
SCORERS = {"precision": make_scorer(precision_score, zero_division=0), "recall": make_scorer(recall_score),
           "f1": make_scorer(f1_score, zero_division=0), "pr_auc": "average_precision", "roc_auc": "roc_auc"}
cv_rows = []
for name, mk in approaches.items():
    r = cross_validate(mk(), X_train, y_train, cv=SKF, scoring=SCORERS, n_jobs=1)
    cv_rows.append(dict(approach=name, precision=r["test_precision"].mean(), recall=r["test_recall"].mean(),
                        f1=r["test_f1"].mean(), pr_auc_mean=r["test_pr_auc"].mean(),
                        pr_auc_fold_std=r["test_pr_auc"].std(ddof=0), roc_auc=r["test_roc_auc"].mean()))
    say(f"{name:<46} PR-AUC {cv_rows[-1]['pr_auc_mean']:.4f} +/- {cv_rows[-1]['pr_auc_fold_std']:.4f}")
cv_tab = pd.DataFrame(cv_rows)
best_i = int(cv_tab["pr_auc_mean"].idxmax())
best_name = cv_tab.loc[best_i, "approach"]
srt = cv_tab.sort_values("pr_auc_mean", ascending=False).reset_index(drop=True)
gap_top2, std_top = float(srt.loc[0, "pr_auc_mean"] - srt.loc[1, "pr_auc_mean"]), float(srt.loc[0, "pr_auc_fold_std"])
near_tie = bool(gap_top2 < std_top)
best_make = approaches[best_name]
smote_structure = " -> ".join(s[0] for s in make_smote_lr().steps)
say(f"BEST by mean CV PR-AUC: {best_name}; gap to runner-up {gap_top2:.4f}, fold std {std_top:.4f}, near-tie {near_tie}")

# ------------------------------------------------------------------ task 5: decision tree, unrestricted vs pruned
def ap_of(model, X, y):
    return float(average_precision_score(y, model.predict_proba(X)[:, 1]))


tree_unl = ft.build_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, False).fit(X_train, y_train)
t_unl = tree_unl.named_steps["model"]
root_lib, p1 = float(t_unl.tree_.impurity[0]), float(y_train.mean())
root_hand = 1 - (p1 ** 2 + (1 - p1) ** 2)
assert abs(root_lib - root_hand) < 1e-9, "root Gini mismatch"
print(f"root Gini by hand {root_hand:.12f} == library {root_lib:.12f}")
gs = GridSearchCV(ft.build_pipeline(DecisionTreeClassifier(criterion="gini", random_state=SEED), freq, False),
                  {"model__max_depth": [2, 3, 4], "model__min_samples_leaf": [25, 50, 100, 200]},
                  cv=SKF, scoring="average_precision", n_jobs=1, refit=True).fit(X_train, y_train)
tree_pr = gs.best_estimator_
tree_stats = pd.DataFrame([
    ["unrestricted", int(t_unl.get_depth()), int(t_unl.get_n_leaves()), ap_of(tree_unl, X_train, y_train), ap_of(tree_unl, X_test, y_test)],
    [f"pruned {gs.best_params_}", int(tree_pr.named_steps['model'].get_depth()), int(tree_pr.named_steps['model'].get_n_leaves()),
     ap_of(tree_pr, X_train, y_train), ap_of(tree_pr, X_test, y_test)]],
    columns=["tree", "depth", "leaves", "train PR-AUC", "test PR-AUC"])
tree_stats["train-test gap"] = tree_stats["train PR-AUC"] - tree_stats["test PR-AUC"]
tree_names = [n.split("__", 1)[1] for n in tree_pr.named_steps["pre"].get_feature_names_out()]
rules = export_text(tree_pr.named_steps["model"], feature_names=tree_names, max_depth=4, show_weights=True)
sc_t = tree_pr.named_steps["pre"].named_transformers_["num"].named_steps["sc"]
used = sorted({tree_names[f] for f in tree_pr.named_steps["model"].tree_.feature if f >= 0})
scale_tab = pd.DataFrame([[f, float(sc_t.mean_[ft.NUM.index(f)]), float(sc_t.scale_[ft.NUM.index(f)])]
                          for f in used if f in ft.NUM], columns=["numeric feature in the rules", "training mean", "training sd"])

# ------------------------------------------------------------------ task 6: threshold by business cost (train OOF only)
oof = cross_val_predict(best_make(), X_train, y_train, cv=SKF, method="predict_proba")[:, 1]
sw = costs.sweep(y_train, oof)
assert sw["threshold"].iloc[0] == 0.05 and sw["threshold"].iloc[-1] == 0.95 and len(sw) == 91
thr = costs.pick_threshold(sw)
oof_cost = float(sw.loc[sw["threshold"] == thr, "cost_per_1000"].iloc[0])
sw.to_csv(SWEEP_PATH, index=False)
final = best_make().fit(X_train, y_train)
proba_te = final.predict_proba(X_test)[:, 1]
m_thr, m_half = eval_at(y_test, proba_te, thr), eval_at(y_test, proba_te, 0.5)
m_never = eval_at(y_test, np.zeros(len(y_test)), 0.5)
m_all = eval_at(y_test, np.ones(len(y_test)), 0.5)
pr_auc_test, roc_auc_test = float(average_precision_score(y_test, proba_te)), float(roc_auc_score(y_test, proba_te))
json.dump({"threshold": thr, "fn_cost_inr": costs.FN_COST, "fp_cost_inr": costs.FP_COST, "model": best_name,
           "selected_on": "training out-of-fold predicted probabilities (5-fold stratified, seed 42)",
           "oof_cost_per_1000": round(oof_cost, 4)}, open(THR_PATH, "w"), indent=1)
say(f"threshold {thr:.2f}; test cost/1000 at threshold {m_thr['cost_per_1000']:.0f} vs 0.5: {m_half['cost_per_1000']:.0f}")

# ------------------------------------------------------------------ task 7: SHAP on the tree-based (XGBoost) model
xgb_pipe = ft.build_pipeline(XGBClassifier(**XGB_KW), freq, False).fit(X_train, y_train)
xgb_model = xgb_pipe.named_steps["model"]
Xt_te = np.asarray(xgb_pipe[:-1].transform(X_test), dtype=float)
full_names = list(xgb_pipe.named_steps["pre"].get_feature_names_out())
short_names = [n.split("__", 1)[1] for n in full_names]
margin = np.asarray(xgb_model.predict(Xt_te, output_margin=True), dtype=float)
proba_x = xgb_model.predict_proba(Xt_te)[:, 1]


def get_shap(model, Xt):
    """Tree SHAP via shap.TreeExplainer; falls back to XGBoost's native TreeSHAP (pred_contribs) if the
    installed shap cannot read the installed XGBoost model."""
    try:
        import shap
        ex = shap.TreeExplainer(model)
        sv = np.asarray(ex.shap_values(Xt), dtype=float)
        if sv.ndim == 3:
            sv = sv[..., -1]
        return sv, float(np.ravel(ex.expected_value)[0]), "shap.TreeExplainer"
    except Exception as e:                      # pragma: no cover (depends on installed versions)
        import xgboost as xgb
        contrib = model.get_booster().predict(xgb.DMatrix(Xt), pred_contribs=True)
        return contrib[:, :-1], float(contrib[0, -1]), f"xgboost pred_contribs (shap failed: {type(e).__name__})"


sv, base, shap_method = get_shap(xgb_model, Xt_te)
assert sv.shape == Xt_te.shape
mean_abs = pd.Series(np.abs(sv).mean(axis=0), index=short_names).sort_values(ascending=False)
shap_top5 = pd.DataFrame({"rank": range(1, 6), "feature": mean_abs.index[:5], "mean_abs_shap (log-odds)": mean_abs.values[:5]})
F_te = ft.build_features(X_test, freq).reset_index(drop=True)
sigmoid = lambda z: 1 / (1 + np.exp(-z))


LABELS = {"distance_km": "distance (km)", "order_value_inr": "order value (INR)", "rider_load": "orders already on the rider",
          "items": "items in the basket", "promo_used": "promo used", "is_peak": "peak-hour order",
          "dist_x_rain": "distance travelled in rain (km)", "dist_x_peak": "distance during peak hours (km)",
          "avg_prep_min": "restaurant's average prep time (min)", "rating": "restaurant rating", "price_tier": "restaurant price tier",
          "rest_freq": "restaurant order volume", "hour": "hour of day", "hour_sin": "hour of day (sine)", "hour_cos": "hour of day (cosine)"}
BINARY = {"promo_used", "is_peak"}


def feature_phrase(i, j):
    kind, feat = full_names[j].split("__", 1)
    if kind == "num":
        v = F_te.iloc[i][feat]
        label = LABELS.get(feat, feat)
        if pd.isna(v):
            return f"{label} is missing (imputed)"
        return f"{label}: {'yes' if v > 0.5 else 'no'}" if feat in BINARY else f"{label} = {v:.4g}"
    col = next(c for c in ft.CAT if feat.startswith(c + "_"))
    cat = feat[len(col) + 1:]
    return f"{col} is {cat}" if Xt_te[i, j] > 0.5 else f"{col} is not {cat}"


order = np.argsort(proba_x)
picks = [("highest risk", int(order[-1])), ("near median", int(order[len(order) // 2])), ("lowest risk", int(order[0]))]
local_rows, sentences = [], []
for label, i in picks:
    gap = abs(base + sv[i].sum() - margin[i])
    assert gap < 1e-4, f"SHAP additivity failed for order index {i}: {gap}"
    top3 = np.argsort(-np.abs(sv[i]))[:3]
    drivers = [f"{feature_phrase(i, j)} ({'raises' if sv[i, j] > 0 else 'lowers'} risk)" for j in top3]
    for j in top3:
        local_rows.append([label, int(test['order_id'].iloc[i]), short_names[j], float(sv[i, j]),
                           "+" if sv[i, j] > 0 else "-", feature_phrase(i, j)])
    sentences.append(f"- **{label.capitalize()} (order {int(test['order_id'].iloc[i])}):** model risk score "
                     f"{proba_x[i]:.0%} against {sigmoid(base):.0%} for an average order; the main drivers are "
                     f"{drivers[0]}, {drivers[1]} and {drivers[2]}.")
    print(f"SHAP additivity OK for {label}: base {base:.5f} + sum {sv[i].sum():.5f} = {base + sv[i].sum():.5f} vs margin {margin[i]:.5f}")
local_tab = pd.DataFrame(local_rows, columns=["order", "order_id", "feature", "shap (log-odds)", "sign", "feature value"])
base_tab = pd.DataFrame([[lab, int(test['order_id'].iloc[i]), base, float(margin[i]), float(proba_x[i])] for lab, i in picks],
                        columns=["order", "order_id", "base value (log-odds)", "model raw margin", "predicted probability"])
xgb_pr_auc_test = float(average_precision_score(y_test, proba_x))

# ------------------------------------------------------------------ task 8: save the final pipeline
joblib.dump(final, MODEL_PATH, compress=3)
size_mb = MODEL_PATH.stat().st_size / 1e6
model_sha = sha256(MODEL_PATH)
assert size_mb < 25, f"model file too large: {size_mb:.1f} MB"
loaded = joblib.load(MODEL_PATH)
assert loaded.steps[0][1].func is ft.build_features and loaded.steps[0][1].kw_args["freq_counts"] == freq
assert np.allclose(loaded.predict_proba(X_test.head(5)), final.predict_proba(X_test.head(5)), atol=1e-12)
assert json.load(open(THR_PATH))["threshold"] == thr
print(f"saved {MODEL_PATH} ({size_mb:.2f} MB), sha256 {model_sha}; threshold file OK")

# ------------------------------------------------------------------ report
leak = pd.DataFrame([
    ["order_id, customer_id", "excluded", "Identifiers: no causal link, memorisation and privacy risk."],
    ["restaurant_id", "transformed", "Raw id excluded; frequency encoding and joined restaurant attributes only."],
    ["order_ts", "transformed", "Replaced by hour, peak flag and sine/cosine of the hour."],
    ["cancelled", "excluded", "The target itself."],
    ["refund_issued", "excluded (NEW in Stage 2)", "Recorded after the order outcome and equal to 1 for every cancelled order (leaky on purpose); it would reveal the answer."],
    ["delivery_time_min", "excluded (NEW in Stage 2)", "Observed only after delivery, and cancelled orders have no real delivery; at order time only the ETA model's estimate exists."],
    ["prep_time_min", "excluded", "Same decision as Stage 1: it is the realised kitchen time, not known at order time; avg_prep_min is used instead."],
    ["rider_load", "KEPT", "Same decision as Stage 1: the dispatch system's current load is known at order time."],
    ["is_value_outlier", "excluded", "Part A bookkeeping flag derived from order value."],
    ["city, items, order_value_inr, distance_km, weather, payment_mode, promo_used", "kept", "All known at checkout."],
], columns=["column", "decision", "reason"])

sweep_view = pd.concat([sw[(sw["threshold"] * 100).round().astype(int) % 5 == 0], sw[sw["threshold"] == thr]]).drop_duplicates("threshold")
sweep_view = sweep_view.sort_values("threshold").reset_index(drop=True)
policy = pd.DataFrame([
    ["never flag (do nothing)", m_never], ["flag every order", m_all],
    ["model at threshold 0.5", m_half], [f"model at chosen threshold {thr:.2f}", m_thr]], columns=["policy", "m"])
policy_tab = pd.DataFrame({"policy": policy["policy"], "flagged per 1000": [m["flagged_per_1000"] for m in policy["m"]],
                           "recall": [m["recall"] for m in policy["m"]], "precision": [m["precision"] for m in policy["m"]],
                           "cost INR/1000 orders": [m["cost_per_1000"] for m in policy["m"]],
                           "saving vs never flag": [m_never["cost_per_1000"] - m["cost_per_1000"] for m in policy["m"]]})
breakeven = costs.FP_COST / (costs.FN_COST + costs.FP_COST)
inflated = any(k in best_name for k in ("balanced", "SMOTE", "scale_pos_weight"))
gap_unl, gap_pr = float(tree_stats.loc[0, "train-test gap"]), float(tree_stats.loc[1, "train-test gap"])

L = []
A = L.append
A("# Part B, Stage 2: cancellation-risk classifier (rare event)\n")
A("All numbers are produced by `scripts/partB_cancel.py` (seed 42). Model selection used only stratified 5-fold CV on the training set; "
  "the threshold was chosen on training out-of-fold predictions; the test set is used only to report figures after those choices.\n")
A("## 1. Framing and imbalance diagnostics\n")
A("Positive class = **cancelled = 1** (the order falls apart before delivery). Business costs: false negative INR 120, false positive INR 15.\n")
A(md(counts))
A(f"\n- Accuracy of a \"never cancelled\" dummy classifier: **{dummy_acc_te:.4f}** on the test set ({dummy_acc_tr:.4f} on train).")
A(f"- Precision-recall AUC of a no-skill classifier = the positive rate = **{ap_noskill:.4f}** (test).\n")
A("Why accuracy and ROC-AUC are poor headline metrics: with about 6.5% positives, a model that never flags anything already scores about 93% accuracy, "
  "and ROC-AUC can look good because the huge number of easy negatives keeps the false-positive rate low even when most flags are wrong. "
  "Precision-recall AUC ignores true negatives and measures how many flagged orders are real cancellations at each level of recall, so it reflects the rare class the business cares about.\n")
A("## 2. Leakage audit with evidence\n")
A(f"A plain logistic regression trained with `refund_issued` and `delivery_time_min` added as features reaches test ROC-AUC **{auc_leak:.4f}** "
  f"(reporting figure) versus **{auc_leakfree_te:.4f}** for the same model on the leak-free features. That near-perfect score is the leak, not skill: "
  "`refund_issued` is recorded after the outcome and `delivery_time_min` exists only after delivery, so neither is available at order time. "
  "Both are removed for everything that follows.\n")
A(md(leak))
A("\n## 3. Logistic regression at the default 0.5 threshold (test set)\n")
A("Default settings:\n")
A(md(cm_table(m_def)))
A("\n" + md(pd.DataFrame([[m_def["precision"], m_def["recall"], m_def["f1"]]], columns=["precision", "recall", "F1"])))
A("\nPrecision, recall and F1 were also computed by hand from the confusion-matrix cells and asserted equal to the scikit-learn values (tolerance 1e-12). "
  f"At 0.5 this model flags only {m_def['tp'] + m_def['fp']} of {len(y_test):,} test orders and finds {m_def['recall']:.0%} of the cancellations: "
  "most real cancellations never reach a probability of 0.5, which is the lesson for a rare class.\n")
A("Class predictions versus predicted probabilities for five test orders picked at different places in the probability ranking (from the top, "
  "through the cut-off, to further down): the class is just 'probability >= 0.5', so two orders with almost the same probability can get different classes, "
  f"{five_missed} of these five orders {'was an actual cancellation' if five_missed == 1 else 'were actual cancellations'} that received the class 'completed'.\n")
A(md(five))
A("\nWith `class_weight=\"balanced\"` (weights inversely proportional to class frequency):\n")
A(md(cm_table(m_bal)))
A("\n" + md(pd.DataFrame([[m_bal["precision"], m_bal["recall"], m_bal["f1"]]], columns=["precision", "recall", "F1"])))
A("\n## 4. Five approaches under stratified 5-fold cross-validation\n")
A("`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, the same folds for every approach; precision, recall and F1 are at the 0.5 threshold. "
  "Approach (c) uses an `imblearn.pipeline.Pipeline` so SMOTE is fitted only on each training fold; the validation fold and the test set are never oversampled. "
  f"Pipeline structure: `{smote_structure}`. (SMOTE runs after one-hot encoding, so synthetic rows can contain fractional dummy values.)\n")
A(md(cv_tab))
A(f"\nBest by mean cross-validated PR-AUC: **{best_name}** ({srt.loc[0, 'pr_auc_mean']:.4f}). The runner-up, {srt.loc[1, 'approach']}, is {gap_top2:.4f} behind, "
  f"and the fold standard deviation of the winner is {std_top:.4f}: "
  + ("**the two best approaches are within one fold standard deviation, so this is a near-tie**; the winner is still chosen by the stated criterion.\n"
     if near_tie else "the gap exceeds one fold standard deviation, so the winner is clearly ahead.\n"))
A("Note: class weights, SMOTE and `scale_pos_weight` change the predicted probabilities (they inflate them), which is why the threshold must be chosen by cost rather than assumed to be 0.5.\n")
A("## 5. Interpretable tree and pruning\n")
A(md(tree_stats))
A(f"\nThe unrestricted tree memorises the training data (train PR-AUC {tree_stats.loc[0, 'train PR-AUC']:.3f}) and the train-test gap is {gap_unl:.3f}; "
  f"after pruning (depth and minimum leaf size chosen by 5-fold CV on PR-AUC) the gap is {gap_pr:.3f}.\n")
A(f"Root Gini impurity by hand: 1 - (p^2 + (1-p)^2) with p = {p1:.6f} gives **{root_hand:.12f}**; the library gives {root_lib:.12f}; assertion within 1e-9 passed.\n")
A("Pruned tree rules (depth at most 4). `weights` are [completed, cancelled] training orders in each leaf. Numeric features are standardised "
  "inside the pipeline, so a threshold t in a rule means original value = t x sd + mean:\n")
A(md(scale_tab))
A("\n```\n" + rules + "```\n")
A("## 6. Threshold tuning by business cost\n")
A(f"Out-of-fold predicted probabilities of the chosen model ({best_name}) on the training set; thresholds 0.05 to 0.95 in steps of 0.01 (91 values); "
  "cost = (120 x false negatives + 15 x false positives) / orders x 1000 (INR per 1,000 orders). Every fifth threshold plus the chosen one are shown; "
  "the full sweep is in `experiments/cancel_threshold_sweep.csv`.\n")
A(md(sweep_view))
A(f"\nChosen threshold (lowest training out-of-fold cost; ties go to the lower threshold): **{thr:.2f}** (cost INR {oof_cost:,.0f} per 1,000 orders out-of-fold). "
  f"For perfectly calibrated probabilities the break-even threshold is 15 / (120 + 15) = {breakeven:.3f}; the chosen value is {'close to' if abs(thr - breakeven) < 0.05 else 'different from'} it"
  f"{'.' if abs(thr - breakeven) < 0.05 else (': this model uses class weighting / oversampling / scale_pos_weight, which inflates its probabilities, so its best threshold sits above the calibrated break-even value.' if inflated else ': the model is not perfectly calibrated and the cost curve is flat near the minimum.')}\n")
A("Test-set results (the threshold is fixed from training data, not tuned on the test set):\n")
A(md(policy_tab))
A("\nConfusion matrix at the chosen threshold:\n")
A(md(cm_table(m_thr)))
A("\nConfusion matrix at 0.5:\n")
A(md(cm_table(m_half)))
A(f"\nTest PR-AUC of the chosen model: **{pr_auc_test:.4f}** (no-skill {ap_noskill:.4f}); test ROC-AUC {roc_auc_test:.4f} (reporting figure). "
  f"At the chosen threshold the team would flag about {m_thr['flagged_per_1000']:.0f} orders per 1,000, catching {m_thr['recall']:.0%} of cancellations, "
  f"and only {m_thr['precision']:.0%} of flags are real cancellations; that is acceptable because a wasted call costs INR 15 while a missed cancellation costs INR 120.\n")
A("## 7. Explanation with SHAP\n")
A(f"SHAP values come from `{shap_method}` for the XGBoost model (fitted on the training set; global importance is computed over the test orders; "
  f"XGBoost test PR-AUC {xgb_pr_auc_test:.4f}). The raw output of XGBoost is the log-odds margin.\n")
A("Global importance (mean absolute SHAP value, log-odds):\n")
A(md(shap_top5))
A("\nThree test orders (highest predicted risk, near the median, lowest). Base value + sum of SHAP values equals the raw margin to within 1e-4 for all three (asserted):\n")
A(md(base_tab))
A("\nTop three contributions per order (sign + raises risk, - lowers it):\n")
A(md(local_tab))
A(f"\nPlain-language reading. The scores are the model's output probabilities; because of class weighting they are inflated (the real cancellation rate is {pos_te:.1%}), "
  "so read them as a risk ranking, not as the literal chance of cancellation:\n")
A("\n".join(sentences))
A("\n\n## 8. Artefacts\n")
A(md(pd.DataFrame([["model file", f"{MODEL_PATH} ({best_name})"], ["size (MB)", f"{size_mb:.2f}"], ["sha256", model_sha],
                   ["threshold file", f"{THR_PATH} (threshold {thr:.2f})"],
                   ["first pipeline step", "FunctionTransformer(build_features, kw_args={'freq_counts': ...})"]], columns=["item", "value"])))
A("\n**Security:** never load a joblib/pickle file from an untrusted source; it can run arbitrary code when loaded."
  + (" The saved model is an imbalanced-learn pipeline, so imbalanced-learn must be installed to load it (SMOTE is skipped when predicting)." if "SMOTE" in best_name else "") + "\n")
notes = Path("reports/partB_cancel_my_analysis.md")
if notes.exists():
    A("## 9. My analysis\n")
    A(notes.read_text(encoding="utf-8"))
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"report written: {REPORT}")