"""Monitoring for the prediction service: structured logging, counters, a gauge and a latency distribution.

PRIVACY BY CONSTRUCTION: PredictionLogger.log() accepts ONLY the six whitelisted fields. It has no parameter for the request body,
so personal data, identifiers or keys cannot reach the log file even by mistake.
"""
import json
import threading
from collections import deque
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

LOG_FIELDS = ("timestamp", "model_version", "endpoint", "prediction", "confidence", "latency_ms")
DISTANCE_BANDS = ((3.0, "short"), (6.0, "medium"))          # same cut points as the Stage 1 residual analysis (km)


def distance_band(distance_km):
    if distance_km is None or not np.isfinite(distance_km):
        return "distance missing"
    for edge, name in DISTANCE_BANDS:
        if distance_km < edge:
            return name
    return "long"


def load_eta_profile(path):
    """Historical ETA error profile per distance band (written by scripts/partE_responsible_ai.py); None if absent."""
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def eta_confidence(profile, distance_km):
    """Confidence of an ETA = the share of past test orders in the same distance band whose absolute error was within 5 minutes."""
    if not profile:
        return None
    band = profile.get("bands", {}).get(distance_band(distance_km))
    return None if not band else float(band["within_5_min"])


def _plain(v):
    if v is None or isinstance(v, (str, bool)):
        return v
    if isinstance(v, (int, np.integer)):
        return int(v)
    if isinstance(v, (float, np.floating)):
        return float(v) if np.isfinite(v) else None
    raise TypeError(f"log values must be plain numbers or strings, got {type(v).__name__}")


class PredictionLogger:
    """One JSON line per prediction request: timestamp, model version, endpoint, prediction, confidence, latency in ms."""

    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, *, model_version, endpoint, prediction, confidence, latency_ms):
        record = {"timestamp": datetime.now(timezone.utc).isoformat(timespec="milliseconds"), "model_version": _plain(model_version),
                  "endpoint": _plain(endpoint), "prediction": _plain(prediction), "confidence": _plain(confidence),
                  "latency_ms": round(float(latency_ms), 3)}
        assert tuple(record) == LOG_FIELDS
        line = json.dumps(record, separators=(",", ":"))
        with self._lock, open(self.path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        return record


class Metrics:
    """Counter (total predictions, total errors), gauge (share of the last 100 cancel-risk predictions that were flagged)
    and a latency distribution (P50 / P95 / P99 per endpoint)."""

    def __init__(self, window=100, max_latencies=50_000):
        self._lock = threading.Lock()
        self.total_predictions = 0           # counter
        self.total_errors = 0                # counter
        self.by_endpoint = {}
        self._flags = deque(maxlen=window)   # gauge source: last `window` cancel-risk flags
        self._lat = {}                       # latency distribution per endpoint
        self._max = max_latencies

    def record(self, endpoint, latency_ms, flag=None):
        with self._lock:
            self.total_predictions += 1
            self.by_endpoint[endpoint] = self.by_endpoint.get(endpoint, 0) + 1
            lat = self._lat.setdefault(endpoint, [])
            lat.append(float(latency_ms))
            if len(lat) > self._max:
                del lat[: len(lat) - self._max]
            if flag is not None:
                self._flags.append(int(flag))

    def record_error(self, endpoint=None):
        with self._lock:
            self.total_errors += 1

    def flagged_share(self):
        with self._lock:
            return float(np.mean(self._flags)) if self._flags else None

    def latency_summary(self, endpoint=None):
        with self._lock:
            vals = [v for e, l in self._lat.items() if endpoint in (None, e) for v in l]
        if not vals:
            return {"count": 0, "p50_ms": None, "p95_ms": None, "p99_ms": None, "mean_ms": None}
        p50, p95, p99 = np.percentile(vals, [50, 95, 99])
        return {"count": len(vals), "p50_ms": float(p50), "p95_ms": float(p95), "p99_ms": float(p99), "mean_ms": float(np.mean(vals))}

    def snapshot(self):
        return {"total_predictions": self.total_predictions, "total_errors": self.total_errors, "by_endpoint": dict(self.by_endpoint),
                "flagged_share_last_100_cancel_predictions": self.flagged_share(), "latency": self.latency_summary()}
