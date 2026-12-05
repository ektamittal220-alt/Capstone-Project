"""Part E, drift detection: reference = data/train.csv; compare with (a) data/test.csv and (b) a shifted copy of the test set.

Run from the repository root:   PYTHONPATH=. python scripts/partE_drift.py
Writes the 'drift' section of reports/partE_serving_and_responsible_ai.md.
"""
import sys
from pathlib import Path

import pandas as pd

from mlops import drift
from src import features as ft
from reporting import PARTE_ORDER, md, update_section

REPORT = "reports/partE_serving_and_responsible_ai.md"
for f in ("data/train.csv", "data/test.csv"):
    if not Path(f).exists():
        sys.exit(f"{f} missing: run scripts/partA_clean_and_audit.py first")
train, test = pd.read_csv("data/train.csv"), pd.read_csv("data/test.csv")
model_inputs = set(ft.RAW_INPUT_COLS)               # prep_time_min is excluded from the models (Part B leakage register)

tab_a = drift.drift_table(train, test, model_inputs)
shifted, current, n_new, target = drift.make_shifted(test)
tab_b = drift.drift_table(train, shifted, model_inputs)
print(tab_a[["input", "bins used", "PSI", "flag"]].to_string(index=False))
print(tab_b[["input", "bins used", "PSI", "flag"]].to_string(index=False))

psi_a, psi_b = tab_a.set_index("input")["PSI"], tab_b.set_index("input")["PSI"]
assert (psi_a <= 0.2).all(), "the unshifted comparison must show no PSI above 0.2"
assert psi_b["distance_km"] > 0.2, "the shifted data set must show significant drift for distance_km"
assert int(train["weather"].isna().sum()) == 193 and int(test["weather"].isna().sum()) == 46, "unexpected missing-weather counts"

L = ["## 5. Drift detection\n",
     "Reference: `data/train.csv` (9,568 orders). Each of the six numeric inputs gets the two-sample Kolmogorov-Smirnov test and the Population Stability Index (10 quantile bins of the reference, duplicate edges dropped, "
     "1e-4 for an empty bin); weather gets a PSI over clear, rain, heavy_rain and missing (a missing value is its own category: "
     f"{int(train['weather'].isna().sum())} of {len(train):,} reference rows and {int(test['weather'].isna().sum())} of {len(test):,} test rows). "
     "Flags: PSI below 0.1 = no drift, 0.1 to 0.2 = monitor, above 0.2 = significant drift. `prep_time_min` is not a model feature (Part B leakage register) but is still monitored as a data input.\n",
     "### (a) Reference versus `data/test.csv`\n", md(tab_a),
     f"\n### (b) Reference versus a shifted copy of the test set\n",
     f"`distance_km` + 4 km; heavy_rain was {current} of {len(test):,} rows ({current / len(test):.1%}) and {n_new} rows of every other weather value (missing included) were relabelled "
     f"heavy_rain at random (seed 42) to reach exactly 25% = {target} rows.\n", md(tab_b),
     f"\nResult: in (a) the largest PSI is {psi_a.max():.4f} ({psi_a.idxmax()}), so nothing exceeds 0.2; in (b) `distance_km` has PSI {psi_b['distance_km']:.3f} (significant) and weather has PSI {psi_b.iloc[-1]:.3f}.\n",
     "### Retraining rule\n",
     "Retrain and re-run the release gates when any model-input feature shows significant drift (PSI above 0.2) on two consecutive weekly checks, or when the weekly cancel-risk PR-AUC measured on newly labelled orders falls below twice the positive rate; "
     "a single 'monitor' flag (PSI 0.1 to 0.2) only triggers a closer look. A drifted input that is not a model feature (such as `prep_time_min`) triggers an upstream data investigation, not a retrain.\n"]
update_section(REPORT, "drift", "\n".join(L), title="# Part E: Serving, MLOps, monitoring and responsible AI", order=PARTE_ORDER,
               tail_file="reports/partE_my_analysis.md")
print("section written: drift")
