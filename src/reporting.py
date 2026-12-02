"""Small helpers for writing Markdown reports from code (no tabulate dependency)."""
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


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
    h = hashlib.sha256()
    with open(Path(path), "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()