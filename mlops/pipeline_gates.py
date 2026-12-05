"""Release gates: three checks that must pass before a model may be released. Exit status 0 = all passed, 1 = at least one failed.

    PYTHONPATH=. python mlops/pipeline_gates.py                                    # normal run
    PYTHONPATH=. python mlops/pipeline_gates.py --simulate-constant-feature distance_km   # deliberately failing run
    PYTHONPATH=. python mlops/pipeline_gates.py --min-minority-share 0.01          # relaxed threshold for a rarer event

The minority-class threshold is a parameter because "rare" is relative: 5% suits a 6.5% cancellation rate, but a naturally rarer event
(for example fraud at 0.5%) would never pass a fixed 5% rule, so the team sets it from the event's real base rate instead of weakening the gate.
"""
import argparse
import json
import sys
from dataclasses import dataclass, field
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from src import features as ft

DEFAULT_MIN_MINORITY_SHARE = 0.05
MIN_RMSE_REDUCTION = 0.30            # ETA test RMSE must be at least 30% below the baseline
MIN_PR_AUC_MULTIPLE = 2.0            # cancel-risk PR-AUC must be at least twice the positive rate


@dataclass
class GateResult:
    name: str
    passed: bool = True
    reasons: list = field(default_factory=list)       # why it failed (or what was verified)
    checks: list = field(default_factory=list)        # human-readable lines for every check performed

    def check(self, ok, description, failure_reason=None):
        self.checks.append(f"{'ok  ' if ok else 'FAIL'} {description}")
        if not ok:
            self.passed = False
            self.reasons.append(failure_reason or description)


def _load(models="models"):
    m = Path(models)
    return (joblib.load(m / "eta_pipeline.joblib"), joblib.load(m / "cancel_pipeline.joblib"),
            float(json.loads((m / "cancel_threshold.json").read_text())["threshold"]))


def data_quality_gate(train, eta_pipe, min_minority_share=DEFAULT_MIN_MINORITY_SHARE):
    g = GateResult("data-quality gate (data/train.csv)")
    X, y = train.drop(columns=[ft.TARGET]), train["cancelled"]
    feats = ft.build_features(X, eta_pipe.steps[0][1].kw_args["freq_counts"])
    g.check(list(feats.columns) == ft.FEATURE_COLS and feats.shape[1] == len(ft.FEATURE_COLS),
            f"exact expected feature count from build_features: {len(ft.FEATURE_COLS)} (found {feats.shape[1]})",
            f"expected {len(ft.FEATURE_COLS)} features named {ft.FEATURE_COLS}, found {feats.shape[1]}")
    Z = eta_pipe[:-1].transform(X)
    Z = Z.toarray() if hasattr(Z, "toarray") else np.asarray(Z)
    width = len(eta_pipe.named_steps["pre"].get_feature_names_out())
    g.check(Z.shape[1] == width, f"transformed matrix width equals the saved pipeline's {width} columns (found {Z.shape[1]})",
            f"transformed width {Z.shape[1]} differs from the saved pipeline's {width}")
    g.check(bool(np.isfinite(Z.astype(float)).all()), "no missing or non-finite values after the pipeline's imputation",
            "missing or non-finite values remain after imputation")
    g.check(set(y.dropna().unique()) <= {0, 1} and y.notna().all() and y.nunique() == 2, "cancelled target is binary (0/1, both present, no gaps)",
            "cancelled is not a clean binary target")
    constant = [c for c in feats.columns if feats[c].nunique(dropna=True) <= 1]
    g.check(not constant, "no constant feature", f"constant feature(s): {', '.join(constant)}")
    share = float(min(y.mean(), 1 - y.mean()))
    g.check(share >= min_minority_share, f"minority-class share {share:.1%} >= {min_minority_share:.1%}",
            f"minority-class share {share:.1%} is below the threshold {min_minority_share:.1%}")
    return g


def model_gate(train, test, eta_pipe, cancel_pipe):
    g = GateResult("model gate (data/test.csv)")
    Xt, yt = test.drop(columns=[ft.TARGET]), test[ft.TARGET].to_numpy(float)
    baseline = float(np.sqrt(np.mean((yt - train[ft.TARGET].mean()) ** 2)))
    rmse = float(np.sqrt(np.mean((yt - eta_pipe.predict(Xt)) ** 2)))
    g.check(rmse <= (1 - MIN_RMSE_REDUCTION) * baseline,
            f"ETA test RMSE {rmse:.3f} is {1 - rmse / baseline:.1%} below the baseline {baseline:.3f} (required: at least {MIN_RMSE_REDUCTION:.0%})",
            f"ETA test RMSE {rmse:.3f} is only {1 - rmse / baseline:.1%} below the baseline {baseline:.3f}; at least {MIN_RMSE_REDUCTION:.0%} required")
    X2, y2 = test.drop(columns=["cancelled", "refund_issued", ft.TARGET]), test["cancelled"].to_numpy(int)
    p = cancel_pipe.predict_proba(X2)[:, 1]
    g.check(bool(np.isfinite(p).all()), "predicted cancel probabilities contain no NaN", "predicted probabilities contain NaN or infinite values")
    if np.isfinite(p).all():
        ap, rate = float(average_precision_score(y2, p)), float(y2.mean())
        g.check(ap >= MIN_PR_AUC_MULTIPLE * rate, f"cancel-risk PR-AUC {ap:.3f} >= {MIN_PR_AUC_MULTIPLE:.0f} x positive rate {rate:.3f}",
                f"cancel-risk PR-AUC {ap:.3f} is below {MIN_PR_AUC_MULTIPLE:.0f} x the positive rate {rate:.3f}")
    return g


def output_gate(test, eta_pipe, cancel_pipe, threshold):
    g = GateResult("output gate (data/test.csv)")
    eta = eta_pipe.predict(test.drop(columns=[ft.TARGET]))
    g.check(bool(np.isfinite(eta).all() and (eta > 0).all()), f"all {len(eta)} ETA predictions are finite and positive (min {eta.min():.2f})",
            f"{int((~(eta > 0)).sum())} ETA prediction(s) are not positive")
    p = cancel_pipe.predict_proba(test.drop(columns=["cancelled", "refund_issued", ft.TARGET]))[:, 1]
    labels = (p >= threshold).astype(int)
    g.check(set(np.unique(labels)) <= {0, 1}, "cancel-risk labels are only 0 or 1", "cancel-risk labels outside {0, 1}")
    return g


def run_gates(train, test, models="models", min_minority_share=DEFAULT_MIN_MINORITY_SHARE, reference_train=None):
    eta, cancel, thr = _load(models)
    ref = reference_train if reference_train is not None else train
    return [data_quality_gate(train, eta, min_minority_share), model_gate(ref, test, eta, cancel), output_gate(test, eta, cancel, thr)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--train", default="data/train.csv")
    ap.add_argument("--test", default="data/test.csv")
    ap.add_argument("--models", default="models")
    ap.add_argument("--min-minority-share", type=float, default=DEFAULT_MIN_MINORITY_SHARE)
    ap.add_argument("--simulate-constant-feature", metavar="COLUMN", help="make COLUMN constant in a COPY of the training data (demonstrates a failing gate)")
    a = ap.parse_args(argv)
    for f in (a.train, a.test, a.models):
        if not Path(f).exists():
            print(f"missing {f}: run Parts A and B first", file=sys.stderr)
            return 2
    train, test = pd.read_csv(a.train), pd.read_csv(a.test)
    candidate = train.copy()
    if a.simulate_constant_feature:
        col = a.simulate_constant_feature
        if col not in candidate.columns:
            print(f"unknown column {col!r}", file=sys.stderr)
            return 2
        candidate[col] = candidate[col].median() if pd.api.types.is_numeric_dtype(candidate[col]) else candidate[col].mode()[0]
        print(f"SIMULATION: column {col} set to a single value in a copy of the training data (data/train.csv is not modified)")
    results = run_gates(candidate, test, a.models, a.min_minority_share, reference_train=train)
    for r in results:
        print(f"[{'PASS' if r.passed else 'FAIL'}] {r.name}")
        for line in r.checks:
            print("       " + line)
        for reason in r.reasons:
            print(f"       reason: {reason}")
    ok = all(r.passed for r in results)
    print("RELEASE GATES: " + ("ALL PASSED" if ok else "FAILED (" + "; ".join(r.name.split(' (')[0] for r in results if not r.passed) + ")"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
