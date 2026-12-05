"""Serving core (no web framework): loads the saved artefacts ONCE, predicts, logs and counts.

app/main.py is a thin FastAPI layer on top of this module. Keeping the logic here means it can be tested without a web server and
guarantees that serving calls exactly the same saved pipelines (and therefore the same build_features) as training.
"""
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd

from app import settings as S
from mlops import monitoring
from src import features as ft

ROOT = Path(__file__).resolve().parents[1]
ORDER_TS_FORMATS = ("%Y-%m-%d %H:%M", "%Y-%m-%d %H:%M:%S")


class InvalidInput(ValueError):
    """Raised for input that passed the schema but cannot be used (e.g. an impossible date); the API maps it to HTTP 422."""


def parse_order_ts(value):
    for f in ORDER_TS_FORMATS:
        try:
            return datetime.strptime(value, f)
        except ValueError:
            continue
    raise InvalidInput(f"order_ts must look like '2026-03-14 19:30' (got {value!r})")


def _sha8(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()[:8]


class ServingState:
    def __init__(self, root=ROOT):
        self.root, self.loaded = Path(root), False
        self.metrics = monitoring.Metrics()
        self.logger = monitoring.PredictionLogger(self.root / "logs" / "predictions.jsonl")
        self.assistant, self.assistant_error = None, None

    # ---------------------------------------------------------------- start-up
    def load(self):
        """Load every artefact once from models/ (only load model files you built yourself: pickles can run code)."""
        m = self.root / "models"
        self.eta, self.cancel = joblib.load(m / "eta_pipeline.joblib"), joblib.load(m / "cancel_pipeline.joblib")
        for name, pipe in (("eta", self.eta), ("cancel", self.cancel)):
            first = pipe.steps[0][1]
            if getattr(first, "func", None) is not ft.build_features:      # training-serving skew guard
                raise RuntimeError(f"the {name} pipeline must start with build_features")
            if "freq_counts" not in (first.kw_args or {}):
                raise RuntimeError(f"the {name} pipeline does not carry the training frequency counts")
        thr = json.loads((m / "cancel_threshold.json").read_text(encoding="utf-8"))
        self.threshold = float(thr["threshold"])
        self.versions = {"eta": f"eta-{_sha8(m / 'eta_pipeline.joblib')}", "cancel": f"cancel-{_sha8(m / 'cancel_pipeline.joblib')}"}
        self.eta_profile = monitoring.load_eta_profile(m / "eta_error_profile.json")
        self.model_names = {"eta": type(self.eta.steps[-1][1]).__name__, "cancel": type(self.cancel.steps[-1][1]).__name__}
        try:                                         # the support assistant needs the Chroma store and the local models
            from app.assistant import get_assistant
            self.assistant = get_assistant()
        except Exception as exc:
            self.assistant, self.assistant_error = None, f"{type(exc).__name__}: {str(exc)[:120]}"
        self.loaded = True
        return self

    # ---------------------------------------------------------------- helpers
    @staticmethod
    def _frame(payload):
        parse_order_ts(str(payload["order_ts"]))                         # validates the date
        return pd.DataFrame([{k: payload[k] for k in ft.RAW_INPUT_COLS}])

    def _timed(self, endpoint, fn):
        t0 = time.perf_counter()
        try:
            out = fn()
        except Exception:
            self.metrics.record_error(endpoint)
            raise
        return out, (time.perf_counter() - t0) * 1000.0

    # ---------------------------------------------------------------- predictions
    def predict_eta(self, payload):
        endpoint = "/predict/eta"
        eta, ms = self._timed(endpoint, lambda: float(self.eta.predict(self._frame(payload))[0]))
        self.metrics.record(endpoint, ms)
        self.logger.log(model_version=self.versions["eta"], endpoint=endpoint, prediction=eta,
                        confidence=monitoring.eta_confidence(self.eta_profile, payload.get("distance_km")), latency_ms=ms)
        return {"eta_minutes": eta, "model_version": self.versions["eta"]}

    def predict_cancel(self, payload):
        endpoint = "/predict/cancel-risk"
        p, ms = self._timed(endpoint, lambda: float(self.cancel.predict_proba(self._frame(payload))[0, 1]))
        flag = int(p >= self.threshold)
        self.metrics.record(endpoint, ms, flag=flag)
        self.logger.log(model_version=self.versions["cancel"], endpoint=endpoint, prediction=p, confidence=max(p, 1.0 - p), latency_ms=ms)
        return {"cancel_probability": p, "flag": flag, "threshold": self.threshold, "model_version": self.versions["cancel"]}

    def support_ask(self, question):
        endpoint = "/support/ask"

        def run():
            if self.assistant is None:        # e.g. inside a container without the Chroma store or the models
                return {"answer": S.REFUSAL, "refused": True, "sources": [],
                        "guardrails": {"assistant_available": False, "reason": self.assistant_error}}
            return self.assistant.support_ask(question)
        res, ms = self._timed(endpoint, run)
        self.metrics.record(endpoint, ms)
        top = (res.get("guardrails", {}).get("threshold") or {}).get("top_similarity")
        self.logger.log(model_version="support-assistant", endpoint=endpoint, prediction="refused" if res["refused"] else "answered",
                        confidence=top, latency_ms=ms)               # never the question text
        return res

    def info(self):
        return {"service": "Zomato-style Order Intelligence API",
                "models": {"eta": {"name": self.model_names["eta"], "version": self.versions["eta"], "file": "models/eta_pipeline.joblib",
                                   "input_features": ft.RAW_INPUT_COLS, "engineered_features": ft.FEATURE_COLS},
                           "cancel_risk": {"name": self.model_names["cancel"], "version": self.versions["cancel"], "file": "models/cancel_pipeline.joblib",
                                           "input_features": ft.RAW_INPUT_COLS, "engineered_features": ft.FEATURE_COLS, "threshold": self.threshold},
                           "support_assistant": {"available": self.assistant is not None,
                                                 "backends": self.assistant.backend_info() if self.assistant else None, "unavailable_reason": self.assistant_error}},
                "excluded_by_design": ["prep_time_min (not known when the estimate is shown)", "refund_issued", "delivery_time_min (for cancel-risk)", "identifiers"]}


STATE = ServingState()
