"""Part E, responsible AI: fairness by city, privacy classification, human-oversight bands, model cards and the ETA error profile.

Run from the repository root (after Part B):   PYTHONPATH=. python scripts/partE_responsible_ai.py
Writes: models/eta_error_profile.json (used by the API for the ETA 'confidence'), docs/model_card_eta.md, docs/model_card_cancel_risk.md,
and the 'fairness', 'privacy', 'oversight' and 'documentation' sections of reports/partE_serving_and_responsible_ai.md.
docs/decisions.md is written by hand (it is not generated).
"""
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

from mlops.monitoring import distance_band
from src import costs, features as ft
from reporting import PARTE_ORDER, md, sha256, update_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
for f in ("data/train.csv", "data/test.csv", "models/eta_pipeline.joblib", "models/cancel_pipeline.joblib", "models/cancel_threshold.json",
          "experiments/experiment_log.csv", "experiments/cancel_threshold_sweep.csv"):
    if not Path(f).exists():
        sys.exit(f"{f} missing: run Parts A and B first")
Path("docs").mkdir(exist_ok=True)


def put(section, text):
    update_section(REPORT, section, text, title="# Part E: Serving, MLOps, monitoring and responsible AI", order=PARTE_ORDER,
                   tail_file="reports/partE_my_analysis.md")


def notes(name):
    p = Path(f"docs/{name}_notes.md")
    return ("\n## Author notes\n\n" + p.read_text(encoding="utf-8")) if p.exists() else ""


def wilson(k, n, z=1.96):
    if n == 0:
        return (np.nan, np.nan)
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(c - h, 0.0), min(c + h, 1.0)


train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
eta, cancel = joblib.load("models/eta_pipeline.joblib"), joblib.load("models/cancel_pipeline.joblib")
thr_info = json.load(open("models/cancel_threshold.json"))
thr = float(thr_info["threshold"])
log = pd.read_csv("experiments/experiment_log.csv")
final = log[log["run_id"] == "FINAL"].iloc[0]
eta_version, cancel_version = f"eta-{sha256('models/eta_pipeline.joblib')[:8]}", f"cancel-{sha256('models/cancel_pipeline.joblib')[:8]}"

# ============================================================ predictions on the test set
Xe, ye = test.drop(columns=[ft.TARGET]), test[ft.TARGET].to_numpy(float)
pe = eta.predict(Xe)
res = ye - pe
Xc, yc = test.drop(columns=["cancelled", "refund_issued", ft.TARGET]), test["cancelled"].to_numpy(int)
pc = cancel.predict_proba(Xc)[:, 1]
flag = (pc >= thr).astype(int)
rmse = float(np.sqrt(np.mean(res ** 2)))
assert abs(rmse - float(final["test_rmse"])) < 1e-3, "saved ETA model does not reproduce the FINAL row of the experiment log"

# ============================================================ ETA error profile (for the API confidence value)
seg = pd.DataFrame({"band": [distance_band(d) for d in test["distance_km"]], "res": res})
profile = {"definition": "confidence = share of test orders in the same distance band whose absolute ETA error was at most 5 minutes",
           "source": "data/test.csv residuals of models/eta_pipeline.joblib", "bands": {}}
band_rows = []
for b in ["short", "medium", "long", "distance missing"]:
    r = seg.loc[seg["band"] == b, "res"].to_numpy()
    if len(r):
        profile["bands"][b] = {"n": int(len(r)), "within_5_min": float(np.mean(np.abs(r) <= 5)), "p05": float(np.percentile(r, 5)), "p95": float(np.percentile(r, 95))}
        band_rows.append([b, len(r), float(np.sqrt(np.mean(r ** 2))), float(np.mean(np.abs(r))), profile["bands"][b]["within_5_min"], profile["bands"][b]["p05"], profile["bands"][b]["p95"]])
json.dump(profile, open("models/eta_error_profile.json", "w"), indent=1)
eta_band_tab = pd.DataFrame(band_rows, columns=["distance band", "orders", "RMSE (min)", "MAE (min)", "share within 5 min", "residual p05", "residual p95"])
eta_city = pd.DataFrame([[c, int((test["city"] == c).sum()), float(np.sqrt(np.mean(res[(test["city"] == c).to_numpy()] ** 2))), float(np.mean(np.abs(res[(test["city"] == c).to_numpy()])))]
                         for c in sorted(test["city"].unique())], columns=["city", "orders", "RMSE (min)", "MAE (min)"])

# ============================================================ (i) fairness by city at the chosen threshold
rows, tpr_lo, tpr_hi = [], [], []
for c in sorted(test["city"].unique()):
    m = (test["city"] == c).to_numpy()
    y_c, f_c = yc[m], flag[m]
    tp, fp = int(((f_c == 1) & (y_c == 1)).sum()), int(((f_c == 1) & (y_c == 0)).sum())
    pos, neg = int((y_c == 1).sum()), int((y_c == 0).sum())
    lo, hi = wilson(tp, pos)
    tpr_lo.append(lo); tpr_hi.append(hi)
    rows.append([c, int(m.sum()), pos, float(f_c.mean()), tp / pos if pos else np.nan, f"{lo:.2f} to {hi:.2f}", fp / neg if neg else np.nan, tp / (tp + fp) if tp + fp else 0.0])
fair = pd.DataFrame(rows, columns=["city", "orders", "cancellations (positives)", "selection rate", "true-positive rate", "TPR 95% interval", "false-positive rate", "precision"])
assert len(fair) == 5
sel, tpr = fair["selection rate"].to_numpy(), fair["true-positive rate"].to_numpy()
dpd, eod = float(sel.max() - sel.min()), float(np.nanmax(tpr) - np.nanmin(tpr))
ratio = float(sel.min() / sel.max()) if sel.max() > 0 else np.nan
ratio_flag = bool(ratio < 0.80)
measures = pd.DataFrame([["demographic parity difference (max - min selection rate)", dpd], ["equal-opportunity difference (max - min true-positive rate)", eod],
                         ["selection ratio (lowest / highest selection rate)", ratio], ["flag (ratio below 0.80)", "FLAGGED" if ratio_flag else "not flagged"]], columns=["measure", "value"])
min_pos, max_pos = int(fair["cancellations (positives)"].min()), int(fair["cancellations (positives)"].max())
overlap = bool(np.nanmax(tpr_lo) <= np.nanmin(tpr_hi))        # do all five 95% intervals share a common value?
put("fairness", "\n".join([
    "## 6. Responsible AI\n", "### (i) Fairness by city\n",
    f"Chosen cancel-risk threshold {thr:.2f} (`models/cancel_threshold.json`), applied to the {len(test):,} test orders. `city` is a model input, so differences can reflect real differences in risk (distance, rider load, weather) as well as bias.\n",
    md(fair), "\n", md(measures),
    f"\n**Interpretation.** The selection ratio is {ratio:.2f}, which is {'below' if ratio_flag else 'above'} the 0.80 rule of thumb, so the selection rates {'differ enough to be flagged' if ratio_flag else 'are reasonably similar across the five cities'}; "
    f"the largest gap in true-positive rate is {eod:.2f}. Each city has only {min_pos} to {max_pos} cancellations in the test set, so the true-positive rates are noisy: "
    + ("the five 95% intervals all share a common range, so a difference of this size is not strong evidence of unfair treatment. " if overlap else
       "some 95% intervals do not overlap, so the gap deserves a closer look (but with so few positives it is still uncertain). ")
    + "These are measurements on synthetic data, not a verdict on any real city.\n",
    "**Mitigation (one option).** Choose a separate cost-optimal threshold per city so the true-positive rates are closer. Trade-off: with so few positives per city the per-city thresholds would be unstable, "
    "equalising recall raises the false-positive rate (more confirmation calls, more cost) in the cities that get a lower threshold, and a city-specific rule is itself a form of different treatment that needs a business and legal review.\n"]))

# ============================================================ (ii) privacy classification
DI, QI, NI = "direct identifier", "quasi-identifier", "non-identifying"
CLASS = {
    "orders.csv": {"order_id": (DI, "unique id of one transaction; links directly to a record"), "customer_id": (DI, "pseudonymous account id; links all of a person's orders"),
                   "restaurant_id": (NI, "identifies a business, not a customer"), "order_ts": (QI, "time to the minute; combined with other fields it can single out an order"),
                   "city": (QI, "coarse location"), "items": (NI, "basket size"), "order_value_inr": (QI, "unusual values (large baskets) can single out an order"),
                   "distance_km": (QI, "proxy for the customer's home location"), "prep_time_min": (NI, "kitchen process measure"), "rider_load": (NI, "operational measure"),
                   "weather": (NI, "public condition"), "payment_mode": (NI, "low-cardinality category"), "promo_used": (NI, "binary flag"),
                   "delivery_time_min": (NI, "service measure"), "cancelled": (NI, "order outcome"), "refund_issued": (NI, "order outcome")},
    "restaurants.csv": {"restaurant_id": (NI, "business id"), "cuisine": (NI, "business attribute"), "rating": (NI, "business attribute"), "avg_prep_min": (NI, "business attribute"), "price_tier": (NI, "business attribute")},
    "customers.csv": {"customer_id": (DI, "pseudonymous account id"), "city": (QI, "coarse location"), "monthly_orders": (QI, "behavioural fingerprint"), "avg_order_value_inr": (QI, "behavioural fingerprint"),
                      "promo_share": (QI, "behavioural fingerprint"), "late_night_share": (QI, "behavioural fingerprint (reveals routine)")},
    "anomaly_truth.csv": {"order_id": (DI, "unique transaction id")},
    "interactions.csv": {"user_id": (DI, "pseudonymous panel id; links all of a person's ratings"), "restaurant_id": (NI, "business id"), "rating": (QI, "a pattern of ratings can fingerprint a person")},
    "tickets.csv": {"ticket_id": (DI, "unique id of a support case"), "text": (DI, "free text can contain names, phone numbers or addresses (treat as personal data)"), "category": (NI, "label")},
    "help_center.json": {"doc_id": (NI, "policy id"), "text": (NI, "public policy text")},
    "golden_set.json": {"question": (NI, "evaluation question written for the project"), "expected_doc_id": (NI, "policy id")},
}
priv_rows = []
for fname, cols in CLASS.items():
    p = Path("data") / fname
    actual = list(pd.read_csv(p, nrows=0).columns) if fname.endswith(".csv") else list(json.load(open(p, encoding="utf-8"))[0].keys())
    assert set(actual) == set(cols), f"{fname}: classification does not match the file's columns/keys {actual}"
    for c in actual:
        priv_rows.append([fname, c, cols[c][0], cols[c][1]])
n_cols = len(priv_rows)
put("privacy", "\n".join([
    "### (ii) Privacy: classification of every data column\n",
    f"All {n_cols} columns / keys of the eight generated data files (six CSV files by column, two JSON files by key). The data are synthetic, but they are classified as if real.\n",
    md(pd.DataFrame(priv_rows, columns=["file", "column / key", "class", "reason"])),
    "\n**Definitions.** Pseudonymisation replaces direct identifiers with a stable code (for example a keyed hash) so records can still be linked, but the original person can be recovered by whoever holds the key or the mapping, so it is still personal data. "
    "Anonymisation removes or aggregates the data so that no individual can be identified by any reasonably likely means, and it cannot be reversed.\n",
    "**Decision for prediction logs: store no identifiers at all.** `logs/predictions.jsonl` holds only timestamp, model version, endpoint, prediction, confidence and latency; the logger has no parameter for a request body, "
    "so identifiers, free text and keys cannot be logged even by mistake. Monitoring needs only aggregate behaviour (counts, distributions, latency), data minimisation is the strongest protection, and a pseudonymised identifier would still be personal data "
    "with a key to guard and a retention period to enforce. If debugging ever requires tracing a single request, use a random per-request id that is not derived from the customer.\n"]))

# ============================================================ (iv) human oversight bands from the Part B cost sweep
sweep = pd.read_csv("experiments/cancel_threshold_sweep.csv")
t_mid = thr
hi_candidates = sweep[(sweep["precision"] >= 0.5) & (sweep["flagged_per_1000"] >= 1) & (sweep["threshold"] > t_mid)]
t_high = float(hi_candidates["threshold"].min()) if len(hi_candidates) else float(min(0.95, max(t_mid + 0.10, sweep["threshold"].max())))
bands = [("low risk", f"below {t_mid:.2f}", "no action", pc < t_mid), ("medium risk", f"{t_mid:.2f} to below {t_high:.2f}", "proactive confirmation message", (pc >= t_mid) & (pc < t_high)),
         ("high risk", f"{t_high:.2f} and above", "human support call", pc >= t_high)]
orows, total_cost = [], 0.0
for name, rng_txt, action, m in bands:
    n_b, canc, comp = int(m.sum()), int((yc[m] == 1).sum()), int((yc[m] == 0).sum())
    cost = costs.FN_COST * canc if action == "no action" else costs.FP_COST * comp
    total_cost += cost
    orows.append([name, rng_txt, action, n_b / len(yc) * 1000, canc / len(yc) * 1000, cost / len(yc) * 1000])
overs = pd.DataFrame(orows, columns=["band", "predicted probability", "action", "orders per 1,000", "cancellations per 1,000", "cost implication (INR per 1,000 orders)"])
never = costs.cost_per_1000(yc, np.zeros(len(yc), dtype=int))
single = costs.cost_per_1000(yc, flag)
put("oversight", "\n".join([
    "### (iv) Human oversight policy\n",
    f"Band edges come from the Part B Stage 2 cost sweep (`experiments/cancel_threshold_sweep.csv`, training out-of-fold predictions): the medium band starts at the cost-optimal threshold {t_mid:.2f}; the high band starts at the lowest threshold above it where out-of-fold precision is at least 50% "
    f"(more likely a real cancellation than not, which justifies a person's time), here {t_high:.2f}. Volumes are measured on the test set.\n",
    md(overs),
    f"\nCost model (from the brief): a missed cancellation costs INR {costs.FN_COST:.0f}, a contact with an order that would have completed costs INR {costs.FP_COST:.0f}; cancellations that are contacted are assumed to be saved. "
    f"The INR {costs.FP_COST:.0f} figure is used for both a message and a call; if a human call costs more, the high-band edge should be re-derived. "
    f"Total expected cost with the three-band policy: INR {total_cost / len(yc) * 1000:,.0f} per 1,000 orders, against INR {single:,.0f} for the single-threshold flag and INR {never:,.0f} for doing nothing. "
    "A person decides on the high band; the model never cancels or penalises a customer by itself.\n"]))

# ============================================================ (iii) model cards
ap, roc, pos_rate = float(average_precision_score(yc, pc)), float(roc_auc_score(yc, pc)), float(yc.mean())
tn, fp_, fn_, tp_ = costs.confusion_counts(yc, flag)
prec, rec, f1 = costs.prf_by_hand(tp_, fp_, fn_)
cost_thr, cost_half = costs.cost_per_1000(yc, flag), costs.cost_per_1000(yc, (pc >= 0.5).astype(int))
baseline = float(np.sqrt(np.mean((ye - train[ft.TARGET].mean()) ** 2)))
eta_model, cancel_model = type(eta.steps[-1][1]).__name__, type(cancel.steps[-1][1]).__name__
Path("docs/model_card_eta.md").write_text("\n".join([
    "# Model card: delivery-time (ETA) estimate\n", f"Version `{eta_version}` · file `models/eta_pipeline.joblib` · model `{eta_model}` inside a scikit-learn pipeline (`build_features` -> preprocessing -> model). All data are synthetic.\n",
    "## Intended use", "Show a customer an estimate of the delivery time (minutes) at the moment of ordering, and feed operations dashboards. Not for rider performance scoring, pay decisions or promises that are legally binding.\n",
    "## Training data", f"`data/train.csv`: {len(train):,} cleaned orders from 1 Jan to 30 Apr 2026 (80% stratified split; the test set of {len(test):,} orders was never used to fit or choose anything). "
    f"Inputs known at order time: {', '.join(ft.RAW_INPUT_COLS)} plus the restaurant's attributes. Excluded on purpose: `prep_time_min` (realised kitchen time, unknown at order time), `refund_issued`, `cancelled`, identifiers.\n",
    "## Metrics (test set)", md(pd.DataFrame([["RMSE (min)", rmse], ["MAE (min)", float(np.mean(np.abs(res)))], ["R-squared", float(1 - np.sum(res ** 2) / np.sum((ye - ye.mean()) ** 2))],
                                              ["baseline RMSE (training mean)", baseline], ["reduction vs baseline", f"{1 - rmse / baseline:.1%}"]], columns=["metric", "value"])),
    "\nBy distance band:\n", md(eta_band_tab), "\nBy city:\n", md(eta_city),
    "\n## Limitations", "- Uses the restaurant's average prep time, so a slow kitchen on a given day is invisible.\n- Errors grow with distance and are largest when `distance_km` is missing (the API requires it).\n- Trained on four months of synthetic data: no festivals, holidays or traffic events.\n- The `confidence` in the logs is the historical share of orders in the same distance band within 5 minutes, not a statistical guarantee.\n",
    "## Ethical considerations", "An optimistic estimate can mislead customers and a pessimistic one can lose orders; show ranges for long trips. The model must not be used to pressure riders. City is an input; check errors by city (table above) after every retraining.\n",
    "## Maintenance", "Release gates (`mlops/pipeline_gates.py`) must pass before any release; drift is checked with `mlops/drift.py` (retraining rule in the report).\n", notes("model_card_eta")]), encoding="utf-8")
Path("docs/model_card_cancel_risk.md").write_text("\n".join([
    "# Model card: cancellation-risk flag\n", f"Version `{cancel_version}` · file `models/cancel_pipeline.joblib` · model `{cancel_model}` ({thr_info.get('model', 'see Part B report')}) · threshold {thr:.2f} (`models/cancel_threshold.json`). All data are synthetic.\n",
    "## Intended use", "Flag orders likely to be cancelled so operations can send a proactive confirmation message or place a human support call. A person decides on the high-risk band; the score must never be used to refuse service, to penalise a customer or for credit-like decisions.\n",
    "## Training data", f"`data/train.csv`: {len(train):,} orders, {train['cancelled'].mean():.1%} cancelled (a rare positive class). Leak-free inputs only: `refund_issued` (recorded after the outcome) and `delivery_time_min` (observed after delivery) are excluded, as are identifiers and `prep_time_min`.\n",
    "## Metrics (test set)", md(pd.DataFrame([["precision-recall AUC", ap], ["no-skill PR-AUC (positive rate)", pos_rate], ["ROC-AUC (reporting only)", roc], [f"recall at threshold {thr:.2f}", rec], [f"precision at threshold {thr:.2f}", prec],
                                              ["F1", f1], ["cost, INR per 1,000 orders, at the chosen threshold", cost_thr], ["cost at threshold 0.5", cost_half], ["cost of never flagging", never]], columns=["metric", "value"])),
    f"\nConfusion matrix at the chosen threshold (tn / fp / fn / tp): {tn} / {fp_} / {fn_} / {tp_}.\n", "By city (the same table as the fairness analysis):\n", md(fair),
    "\n## Limitations", f"- Most flagged orders are false alarms (precision {prec:.0%}); that is intended, because a wasted call costs INR {costs.FP_COST:.0f} and a missed cancellation INR {costs.FN_COST:.0f}.\n- Probabilities may be inflated by class weighting or oversampling: use them as a risk score and rely on the cost-chosen threshold, not on 0.5.\n- Few cancellations per city (see the fairness table) make per-city rates noisy.\n- Synthetic data: real cancellations have causes this data does not contain.\n",
    "## Ethical considerations", f"Fairness by city was measured (selection ratio {ratio:.2f}; see the report). The oversight policy keeps a human in the loop for the high-risk band. Cancellation risk must not drive pricing, account limits or any penalty. Logs store no identifiers.\n",
    "## Maintenance", "Re-check the threshold when the cost inputs change; release gates and drift checks apply as for the ETA model.\n", notes("model_card_cancel_risk")]), encoding="utf-8")
put("documentation", "\n".join(["### (iii) Documentation\n",
    "- `docs/model_card_eta.md` and `docs/model_card_cancel_risk.md` (generated from the saved models and the test set: intended use, training data, metrics overall and by segment, limitations, ethical considerations).",
    "- `docs/decisions.md`: decision records (context, decision, consequence) and a short risk register (written by hand).",
    "- `docs/verification_log.md`: evidence from the tests, the release gates, the latency run and the container (generated by `scripts/partE_verify.py`).\n"]))
print(f"fairness: selection ratio {ratio:.2f} (flagged: {ratio_flag}); oversight bands {t_mid:.2f} / {t_high:.2f}; privacy rows {n_cols}; model cards written; ETA profile written")
