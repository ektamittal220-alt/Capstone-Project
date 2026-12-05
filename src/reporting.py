"""Small helpers for writing Markdown reports from code (no tabulate dependency)."""
import hashlib
import re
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
    return str(v).replace("|", "/")          # a pipe inside a cell would break the Markdown table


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


PARTE_ORDER = ["api", "packaging", "gates", "monitoring", "drift", "fairness", "privacy", "oversight", "documentation"]
PARTD_ORDER = ["backends", "triage", "index", "retrieval", "threshold", "input_guard", "harmful", "output_guard", "judge"]


def update_section(path, section_id, text, title="# Part D: Support assistant", order=PARTD_ORDER,
                   tail_file="reports/partD_my_analysis.md"):
    """Several scripts write ONE report. Each script owns one section (between BEGIN/END markers); running a script again
    replaces only its own section. If reports/partD_my_analysis.md exists it is appended at the end."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sections = {}
    if path.exists():
        for m in re.finditer(r"<!-- BEGIN (\w+) -->\n(.*?)\n<!-- END \1 -->", path.read_text(encoding="utf-8"), flags=re.S):
            sections[m.group(1)] = m.group(2)
    sections[section_id] = text.strip("\n")
    ids = [i for i in order if i in sections] + [i for i in sections if i not in order]
    parts = [title, ""]
    for i in ids:
        parts += [f"<!-- BEGIN {i} -->", sections[i], f"<!-- END {i} -->", ""]
    tail = Path(tail_file)
    if tail.exists():
        parts += ["## My analysis", "", tail.read_text(encoding="utf-8")]
    path.write_text("\n".join(parts), encoding="utf-8")




