"""Part B, Stage 3: neural-network challenger for cancellation risk (PyTorch) versus the Stage 2 model.

Run from the repository root (after scripts/partB_cancel.py):   PYTHONPATH=. python scripts/partB_neural.py
Reads : data/train.csv, data/test.csv, models/cancel_pipeline.joblib, models/cancel_threshold.json
Writes: models/cancel_mlp.pt, models/cancel_mlp_threshold.json, reports/partB_neural_challenger.md
Protocol: the network is trained on 80% of the training set and early-stopped on the other 20% (stratified,
seed 42). Its decision threshold is chosen by business cost on those VALIDATION predictions. The test set is
used only once, at the end, to compare both models.
"""
import json
import sys
import time
from pathlib import Path
import joblib
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.model_selection import train_test_split

from src import costs, features as ft, mlp          # noqa: F401  (features import lets joblib resolve build_features)
from src.reporting import md

SEED = 42
np.random.seed(SEED)
CKPT, S2_MODEL, S2_THR = Path("models/cancel_mlp.pt"), Path("models/cancel_pipeline.joblib"), Path("models/cancel_threshold.json")
NN_THR, REPORT = Path("models/cancel_mlp_threshold.json"), Path("reports/partB_neural_challenger.md")
for p in (CKPT.parent, REPORT.parent):
    p.mkdir(exist_ok=True)
for f in ("data/train.csv", "data/test.csv", str(S2_MODEL), str(S2_THR)):
    if not Path(f).exists():
        sys.exit(f"{f} missing: run scripts/partA_clean_and_audit.py and scripts/partB_cancel.py first")

# ------------------------------------------------------------------ data: same files, same fitted preprocessing as Stage 2
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
DROP = ["cancelled", "refund_issued", "delivery_time_min"]                 # target + the two leaky columns (Stage 2)
X_train, y_train = train.drop(columns=DROP), train["cancelled"].to_numpy(dtype=int)
X_test, y_test = test.drop(columns=DROP), test["cancelled"].to_numpy(dtype=int)

s2 = joblib.load(S2_MODEL)                      # only load model files you built yourself
s2_info = json.load(open(S2_THR))
assert s2.steps[0][0] == "fe" and s2.steps[1][0] == "pre", "unexpected Stage 2 pipeline layout"
fe_step, pre_step = s2.steps[0][1], s2.steps[1][1]      # the fitted build_features step and fitted preprocessing


def to_dense(X):
    Z = pre_step.transform(fe_step.transform(X))
    Z = Z.toarray() if hasattr(Z, "toarray") else Z
    Z = np.asarray(Z, dtype=np.float32)
    assert np.isfinite(Z).all(), "non-finite values after preprocessing"
    return Z


Z_all, Z_te = to_dense(X_train), to_dense(X_test)
d = Z_all.shape[1]
idx_tr, idx_va = train_test_split(np.arange(len(y_train)), test_size=0.2, stratify=y_train, random_state=SEED)
Z_tr, Z_va, y_tr, y_va = Z_all[idx_tr], Z_all[idx_va], y_train[idx_tr], y_train[idx_va]
print(f"Features {d} | network-train {len(y_tr)} (positives {int(y_tr.sum())})| validation {len(y_va)} (positives {int(y_va.sum())}) | test {len(y_test)}")

# ------------------------------------------------------------------ task 17: parameter counts two ways
pc = mlp.parameter_counts(d)
layer_rows = [["Linear(%d, 64)" % d, d * 64 + 64], ["BatchNorm1d(64): scale + shift", 2 * 64],
              ["Linear(64, 32)", 64 * 32 + 32], ["BatchNorm1d(32): scale + shift", 2 * 32], ["Linear(32, 1)", 32 * 1 + 1]]
assert sum(r[1] for r in layer_rows) == pc["formula"]
print(f"Parameter count by formula = {pc['formula']} | by sum(p.numel()) = {pc['library']}")
assert pc["formula"] == pc["library"], "parameter counts differ"

# ------------------------------------------------------------------ tasks 18-20: train, early-stop, checkpoint
t_train = time.time()
res = mlp.fit(Z_tr, y_tr, Z_va, y_va, CKPT, max_epochs=60, patience=8, batch_size=256)
train_seconds = time.time() - t_train
hist = pd.DataFrame(res["history"])
hist["note"] = ""
hist.loc[hist["epoch"] == res["best_epoch"], "note"] = "best (checkpoint saved)"
if res["early_stopped"]:
    hist.loc[hist["epoch"] == res["stopped_epoch"], "note"] += ("; " if hist.loc[hist["epoch"] == res["stopped_epoch"], "note"].iloc[0] else "") + "early stop"
lr_drops = [int(hist["epoch"].iloc[i]) for i in range(1, len(hist)) if hist["lr"].iloc[i] < hist["lr"].iloc[i - 1] - 1e-15]

# checkpoint reload: fresh model, saved weights, logits on the validation set must match
predict_logits = mlp.load_predictor(CKPT, d)
reload_diff = float(np.max(np.abs(predict_logits(Z_va) - res["ref_val_logits"])))
assert reload_diff < 1e-6, f"checkpoint reload mismatch: {reload_diff}"
print(f"Checkpoint reload OK: max |logit difference| = {reload_diff:.2e}")

sigmoid = lambda z: 1.0 / (1.0 + np.exp(-np.asarray(z, dtype=float)))
p_va = sigmoid(predict_logits(Z_va))

# ------------------------------------------------------------------ task 21: thresholds without touching the test set
sw_va = costs.sweep(y_va, p_va)                                     # 0.05 .. 0.95, validation predictions
thr_nn = costs.pick_threshold(sw_va)
val_cost_at_thr = float(sw_va.loc[sw_va["threshold"] == thr_nn, "cost_per_1000"].iloc[0])
json.dump({"threshold": thr_nn, "selected_on": "validation predictions (20% stratified holdout of the training set)",
           "validation_cost_per_1000": round(val_cost_at_thr, 4), "checkpoint": str(CKPT)}, open(NN_THR, "w"), indent=1)
thr_s2 = float(s2_info["threshold"])                                # chosen on training out-of-fold predictions in Stage 2
s2_name = str(s2_info.get("model", "Stage 2 model"))

# ------------------------------------------------------------------ test set: used once from here on
p_nn = sigmoid(predict_logits(Z_te))
p_s2 = s2.predict_proba(X_test)[:, 1]


def evaluate(y, proba, thr):
    pred = (proba >= thr).astype(int)
    tn, fp, fn, tp = costs.confusion_counts(y, pred)
    pr, rc, f1 = costs.prf_by_hand(tp, fp, fn)
    return dict(threshold=thr, pr_auc=float(average_precision_score(y, proba)), roc_auc=float(roc_auc_score(y, proba)),
                recall=rc, precision=pr, f1=f1, flagged_per_1000=(tp + fp) / len(y) * 1000,
                cost=costs.cost_per_1000(y, pred), tn=tn, fp=fp, fn=fn, tp=tp)

 #----------------------------------------------------------------------------------------------------------------------------
ev_s2, ev_nn = evaluate(y_test, p_s2, thr_s2), evaluate(y_test, p_nn, thr_nn)
cost_never = costs.cost_per_1000(y_test, np.zeros(len(y_test), dtype=int))
#cmp_tab = pd.DataFrame([
#    [f"Stage 2 best: {s2_name}", ev_s2["threshold"], ev_s2["pr_auc"], ev_s2["recall"], ev_s2["precision"], ev_s2["cost"], ev_s2["flagged_per_1000"], ev_s2["roc_auc"]],
#    ["PyTorch MLP (64-32-1)", ev_nn["threshold"], ev_nn["pr_auc"], ev_nn["recall"], ev_nn["precision"], ev_nn["cost"], ev_nn["flagged_per_1000"], ev_nn["roc_auc"]],
#], columns=["model", "threshold", "PR-AUC", "recall", "precision", "cost INR per 1,000 orders", "flagged per 1,000", "ROC-AUC"])
#print(cmp_tab.to_string(index=False))
#----------------------------------------------------------------------------------------------------

import pandas as pd

cmp_tab = pd.DataFrame(
    [
        [f"Stage 2 best: {s2_name}", ev_s2["threshold"], ev_s2["pr_auc"], ev_s2["recall"],
         ev_s2["precision"], ev_s2["cost"], ev_s2["flagged_per_1000"], ev_s2["roc_auc"]],
        ["PyTorch MLP (64-32-1)", ev_nn["threshold"], ev_nn["pr_auc"], ev_nn["recall"],
         ev_nn["precision"], ev_nn["cost"], ev_nn["flagged_per_1000"], ev_nn["roc_auc"]],
    ],
    columns=["model", "threshold", "PR-AUC", "recall", "precision",
             "cost INR per 1,000 orders", "flagged per 1,000", "ROC-AUC"],
)

# Short display names so the table fits on one screen
short_names = {cmp_tab.loc[0, "model"]: "XGBoost (Stage 2)",
               cmp_tab.loc[1, "model"]: "PyTorch MLP (Stage 3)"}
view = cmp_tab.assign(model=cmp_tab["model"].map(short_names)).set_index("model")

# Metrics where higher is better vs lower is better
higher_better = ["PR-AUC", "recall", "precision", "ROC-AUC"]
lower_better = ["cost INR per 1,000 orders"]

formats = {
    "threshold": "{:.2f}",
    "PR-AUC": "{:.4f}",
    "recall": "{:.2%}",
    "precision": "{:.2%}",
    "cost INR per 1,000 orders": "INR {:,.0f}",
    "flagged per 1,000": "{:,.1f}",
    "ROC-AUC": "{:.4f}",
}

# Metrics as rows, models as columns: easier to compare side by side
pretty = pd.DataFrame(
    {m: [formats[c].format(view.loc[m, c]) for c in view.columns] for m in view.index},
    index=view.columns,
)

# Winner column
winner = {}
for c in view.columns:
    if c in higher_better:
        winner[c] = view[c].idxmax()
    elif c in lower_better:
        winner[c] = view[c].idxmin()
    else:
        winner[c] = "-"
pretty["better model"] = pd.Series(winner)
pretty.index.name = "metric"

line = "=" * 78
print(line)
print("MODEL COMPARISON ON THE TEST SET (cancellation risk)")
print(line)
print(pretty.to_string())
print("-" * 78)

# Business reading
cost_s2 = view.iloc[0]["cost INR per 1,000 orders"]
cost_nn = view.iloc[1]["cost INR per 1,000 orders"]
cheaper = view["cost INR per 1,000 orders"].idxmin()
diff = abs(cost_s2 - cost_nn)
print(f"Cheaper model: {cheaper} (by INR {diff:,.0f} per 1,000 orders)")

# Optional: saving versus never flagging (uses the figure from your report)
never_flag_cost = 7876.25
print("\nSaving versus never flagging (INR per 1,000 orders)")
for m in view.index:
    print(f"  {m:<24} {never_flag_cost - view.loc[m, 'cost INR per 1,000 orders']:>10,.0f}")
print(line)

# Save for the report
#cmp_tab.to_csv("reports/model_comparison.csv", index=False)
#with open("reports/model_comparison.md", "w", encoding="utf-8") as f:
#    f.write(pretty.to_markdown())




# paired bootstrap of the test set: is any difference bigger than resampling noise?
def bootstrap(y, pn, tn_, ps, ts_, reps=1000, seed=SEED):
    rng = np.random.default_rng(seed)
    pred_n, pred_s = (pn >= tn_).astype(int), (ps >= ts_).astype(int)
    d_ap, d_cost = [], []
    for _ in range(reps):
        i = rng.integers(0, len(y), len(y))
        if y[i].sum() == 0:
            continue
        d_ap.append(average_precision_score(y[i], pn[i]) - average_precision_score(y[i], ps[i]))
        d_cost.append(costs.cost_per_1000(y[i], pred_s[i]) - costs.cost_per_1000(y[i], pred_n[i]))   # > 0: network cheaper
    return np.array(d_ap), np.array(d_cost)


d_ap, d_cost = bootstrap(y_test, p_nn, thr_nn, p_s2, thr_s2)
ap_lo, ap_hi = np.percentile(d_ap, [2.5, 97.5])
c_lo, c_hi = np.percentile(d_cost, [2.5, 97.5])
nn_sig_better, s2_sig_better = bool(c_lo > 0), bool(c_hi < 0)
boot_tab = pd.DataFrame([
    ["PR-AUC: network minus Stage 2", ev_nn["pr_auc"] - ev_s2["pr_auc"], ap_lo, ap_hi],
    ["cost saving per 1,000 orders (INR): Stage 2 minus network (positive = network cheaper)", ev_s2["cost"] - ev_nn["cost"], c_lo, c_hi],
], columns=["quantity", "point estimate", "95% bootstrap low", "95% bootstrap high"])


# operating cost: file size and end-to-end batch latency (preprocessing included for both)
def median_seconds(fn, repeat=5):
    ts = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


ms_nn = median_seconds(lambda: predict_logits(to_dense(X_test))) / len(X_test) * 1e6
ms_s2 = median_seconds(lambda: s2.predict_proba(X_test)) / len(X_test) * 1e6
mb_nn, mb_s2 = CKPT.stat().st_size / 1e6, S2_MODEL.stat().st_size / 1e6
ops_tab = pd.DataFrame([[f"Stage 2: {s2_name}", mb_s2, ms_s2, "scikit-learn / XGBoost (no PyTorch)"],
                        ["PyTorch MLP", mb_nn, ms_nn, "PyTorch needed at serving (large install)"]],
                       columns=["model", "file size (MB)", "ms per 1,000 orders (batch, this CPU)", "serving dependency"])

# ------------------------------------------------------------------ recommendation (at most 150 words)
n_te = len(y_test)
if nn_sig_better:
    reco = (f"Serve the neural network. On the same {n_te:,} test orders it costs INR {ev_nn['cost']:,.0f} per 1,000 orders against "
            f"{ev_s2['cost']:,.0f} for the Stage 2 model, {s2_name}, and the 95% bootstrap interval of the saving (INR {c_lo:,.0f} to {c_hi:,.0f}) "
            f"excludes zero; PR-AUC is {ev_nn['pr_auc']:.3f} versus {ev_s2['pr_auc']:.3f}. Against that, it is a black box that is harder to explain to "
            f"operations and fairness reviewers, and it needs PyTorch when serving ({ms_nn:.0f} ms versus {ms_s2:.0f} ms per 1,000 orders). "
            "Adopt it only once explanations and a drift plan exist; otherwise keep Stage 2.")
else:
    reco = (f"Serve the Stage 2 model: {s2_name}. On the same {n_te:,} test orders it costs INR {ev_s2['cost']:,.0f} per 1,000 orders against "
            f"{ev_nn['cost']:,.0f} for the network (PR-AUC {ev_s2['pr_auc']:.3f} versus {ev_nn['pr_auc']:.3f}); the 95% bootstrap interval of the network's saving, "
            f"INR {c_lo:,.0f} to {c_hi:,.0f}, {'is below zero' if s2_sig_better else 'includes zero'}, so the network shows no reliable accuracy gain. "
            f"Stage 2 is easier to explain (linear coefficients or exact TreeSHAP) and simpler to operate: a {mb_s2:.2f} MB file that needs no PyTorch; "
            f"batch latency is {ms_s2:.0f} ms versus {ms_nn:.0f} ms per 1,000 orders. Keep the network as a challenger and retest it when more data arrives.")
n_words = len(reco.split())
assert n_words <= 150, f"recommendation has {n_words} words"

# ------------------------------------------------------------------ report
L = []
A = L.append
A("# Part B, Stage 3: neural-network challenger (PyTorch)\n")
A("All numbers are produced by `scripts/partB_neural.py` and `src/mlp.py` (seed 42). The network uses the same `data/train.csv` and `data/test.csv` "
  "and the same fitted `build_features` + preprocessing objects that are stored inside the Stage 2 pipeline (`models/cancel_pipeline.joblib`), "
  "converted to dense arrays. The test set is used only once, at the end, to compare the two models.\n")
A("## 1. Architecture and parameter count\n")
A(f"`CancelMLP(nn.Module)`: input layer of {d} preprocessed features, hidden layers of 64 and 32 units, each hidden linear layer followed by "
  "batch normalisation and then ReLU (batch norm before the activation), and one output unit with neither batch normalisation nor ReLU. "
  "All linear layers use He (Kaiming) normal initialisation with zero biases.\n")
A("```\n" + mlp.architecture_text(d) + "\n```\n")
A(md(pd.DataFrame(layer_rows + [["TOTAL by formula (linear: inputs x outputs + biases, plus batch-norm scale and shift)", pc["formula"]]],
                  columns=["layer", "trainable parameters"])))
A(f"\nBy `sum(p.numel() for p in model.parameters())`: **{pc['library']:,}**. By formula: **{pc['formula']:,}**. Asserted equal. "
  "(Batch-norm running mean and variance are buffers, not trainable parameters.)\n")
A("## 2. Loss, optimiser and data\n")
A(f"- Loss: `BCEWithLogitsLoss` (sigmoid + binary cross-entropy in the numerically stable combined form) with `pos_weight` = negative/positive ratio of the network-training labels.")
A("- Optimiser: Adam, learning rate 0.001, weight decay 1e-5. Mini-batches of 256 with shuffling on (`drop_last=True`, because a batch of one row cannot be batch-normalised).")
A("- Per batch, in order: zero the gradients, forward pass, loss, backward pass, optimiser step. Evaluation uses `model.eval()` and `torch.no_grad()`.")
A(f"- Split of the training set (stratified on `cancelled`, seed 42): {len(y_tr):,} rows to train ({int(y_tr.sum())} cancelled) and {len(y_va):,} rows for validation ({int(y_va.sum())} cancelled).")
A("- Scheduler: `ReduceLROnPlateau` on validation PR-AUC (factor 0.5, patience 3). Early stopping on validation PR-AUC: patience 8, at most 60 epochs.")
A(f"- Training took {train_seconds:.0f} seconds on this machine.\n")
A("## 3. Training log (one row per epoch)\n")
A("`lr` is the learning rate used during that epoch (`optimizer.param_groups[0][\"lr\"]`).\n")
A(md(hist))
A(f"\nBest validation PR-AUC **{res['best_val_pr_auc']:.4f}** at epoch **{res['best_epoch']}**. "
  + (f"Early stopping triggered at epoch **{res['stopped_epoch']}** (no improvement for 8 epochs). " if res["early_stopped"]
     else f"Early stopping did **not** trigger; training ran the full {res['stopped_epoch']} epochs. ")
  + (f"The scheduler halved the learning rate at epoch(s) {', '.join(map(str, lr_drops))}.\n" if lr_drops else "The scheduler never reduced the learning rate.\n"))
A(f"Checkpoint check: the best weights were saved with `torch.save(model.state_dict(), \"models/cancel_mlp.pt\")`, reloaded into a freshly constructed model, and the "
  f"validation logits match the in-memory best model to within 1e-6 (maximum difference {reload_diff:.2e}; asserted).\n")
A("## 4. Decision threshold for the network\n")
A(f"Same rule as Stage 2: sweep 0.05 to 0.95 in steps of 0.01 and take the lowest expected cost (120 x false negatives + 15 x false positives, per 1,000 orders). "
  f"For the network the sweep uses its **validation** predictions (never the test set): chosen threshold **{thr_nn:.2f}** (validation cost INR {val_cost_at_thr:,.0f} per 1,000 orders). "
  f"The Stage 2 model keeps its threshold **{thr_s2:.2f}**, chosen on training out-of-fold predictions. "
  f"Caveat: the validation set has only {int(y_va.sum())} cancellations and was also used for early stopping, so the network's threshold is noisier and slightly optimistic compared with Stage 2's.\n")
A("## 5. Test-set comparison\n")
A(md(cmp_tab))
A(f"\nReference: never flagging anything costs INR {cost_never:,.0f} per 1,000 test orders. Confusion counts at the chosen thresholds "
  f"(tn / fp / fn / tp): Stage 2 {ev_s2['tn']} / {ev_s2['fp']} / {ev_s2['fn']} / {ev_s2['tp']}; network {ev_nn['tn']} / {ev_nn['fp']} / {ev_nn['fn']} / {ev_nn['tp']}.\n")
A(f"With only {int(y_test.sum())} cancellations in the test set, differences can be noise. Paired bootstrap of the test orders (1,000 resamples, seed 42):\n")
A(md(boot_tab))
A("\nOperating cost:\n")
A(md(ops_tab))
A("\n## 6. Recommendation\n")
A(reco + f"\n\n({n_words} words)\n")
A("## 7. Limitations\n")
A("- One training run (one seed); a network's result varies a little with the seed, so small differences should not be over-read.")
A("- The preprocessing statistics (imputer, scaler) were fitted on the whole training set, including the validation rows' features (no target), as in Stage 2.")
A("- Class weighting inflates the network's probabilities; that is why the threshold is chosen by cost, not set to 0.5.")
A("- A model file can run code when loaded: load `cancel_pipeline.joblib` and `cancel_mlp.pt` only from sources you trust (the checkpoint is loaded with `weights_only=True`).\n")
notes = Path("reports/partB_neural_my_analysis.md")
if notes.exists():
    A("## 8. My analysis\n")
    A(notes.read_text(encoding="utf-8"))
REPORT.write_text("\n".join(L), encoding="utf-8")
print(f"Report written: {REPORT}")