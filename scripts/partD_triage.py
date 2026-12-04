"""Part D, task 1: prompt-engineered ticket triage (zero-shot versus few-shot).

Run from the repository root:   PYTHONPATH=. python scripts/partD_triage.py
Writes: prompts/triage_zero_shot.txt, prompts/triage_few_shot.txt, and the 'triage' section of reports/partD_support_assistant.md
Backend: PARTD_LLM=auto|qwen|stub (see app/settings.py).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))

import numpy as np
import pandas as pd

from app import llm as llm_mod
from app import settings as S
from src._reporting import md, update_section

np.random.seed(S.SEED)
if not Path(S.TICKETS).exists():
    sys.exit("data/tickets.csv missing: run python data/generate_data.py first")
Path("prompts").mkdir(exist_ok=True)

# ---------------------------------------------------------------- the 100 evaluation tickets and the few-shot examples
tickets = pd.read_csv(S.TICKETS)
assert sorted(tickets["category"].unique()) == sorted(S.LABELS)
eval_df = tickets.sample(100, random_state=S.SEED)                       # exactly the sampled 100 tickets
assert len(eval_df) == 100
eval_texts = set(eval_df["text"])

# the 600 tickets share a few distinct texts, so disjointness must be checked on the TEXT, not the ticket_id
unused = {c: sorted(set(tickets.loc[tickets["category"] == c, "text"]) - eval_texts) for c in S.LABELS}
for c in S.LABELS:
    assert len(unused[c]) >= 11, f"only {len(unused[c])} unused distinct texts for {c}"
# one example per category: the SHORTEST unused text (a clean, unambiguous complaint without a noisy ending), ties alphabetical
examples = [(c, sorted(unused[c], key=lambda t: (len(t), t))[0]) for c in S.LABELS]
assert all(text not in eval_texts for _, text in examples), "a few-shot example text occurs in the evaluation sample"
print("few-shot example texts are disjoint (by text) from the 100 evaluation tickets; unused distinct texts per category:",
      {c: len(v) for c, v in unused.items()})

HEADER = (
    "Role: You are a customer-support ticket triage assistant for a food-delivery company.\n"
    "Task: Read the customer ticket and assign it to exactly one category.\n"
    f"Allowed categories: {', '.join(S.LABELS)}\n"
    "Constraints:\n"
    "- Choose exactly one category from the allowed list. Do not invent new categories.\n"
    "- Do not explain your choice and do not add any text outside the JSON.\n"
    'Output format: a JSON object with one key, category, for example {"category": "refund"}\n')
ZERO = HEADER + "Ticket: {ticket}\nAnswer:\n"
shots = "".join(f'Ticket: {t}\nAnswer: {{"category": "{c}"}}\n' for c, t in examples)
FEW = HEADER + "Worked examples:\n" + shots + "Now classify this ticket.\nTicket: {ticket}\nAnswer:\n"
Path("prompts/triage_zero_shot.txt").write_text(ZERO, encoding="utf-8")
Path("prompts/triage_few_shot.txt").write_text(FEW, encoding="utf-8")


# ---------------------------------------------------------------- evaluation
def evaluate(prompt_text):
    llm = llm_mod.get_llm()
    preds, valid, raws = [], [], []
    for t in eval_df["text"]:
        r = llm_mod.classify_ticket(t, prompt_text, llm)
        preds.append(r["category"]); valid.append(r["valid"]); raws.append(r["raw"])
    y, p = eval_df["category"].to_numpy(), np.array([x if x else "(invalid)" for x in preds], dtype=object)
    acc = float(np.mean(y == p))
    invalid = float(np.mean([not v for v in valid]))
    rows = []
    for c in S.LABELS:
        tp = int(((y == c) & (p == c)).sum())
        rows.append([c, tp / max(int((p == c).sum()), 1) if (p == c).any() else 0.0, tp / int((y == c).sum()), int((y == c).sum())])
    per_class = pd.DataFrame(rows, columns=["category", "precision", "recall", "tickets"])
    cm = pd.DataFrame([[int(((y == a) & (p == b)).sum()) for b in S.LABELS + ["(invalid)"]] for a in S.LABELS],
                      index=S.LABELS, columns=S.LABELS + ["(invalid)"]).rename_axis("true \\ predicted").reset_index()
    return {"acc": acc, "invalid": invalid, "n_invalid": int(sum(not v for v in valid)), "per_class": per_class, "cm": cm}


res0, res1 = evaluate(ZERO), evaluate(FEW)
print(f"zero-shot accuracy {res0['acc']:.3f} (invalid {res0['invalid']:.1%}); few-shot accuracy {res1['acc']:.3f} (invalid {res1['invalid']:.1%})")
rc = res1["per_class"].set_index("category")["recall"] - res0["per_class"].set_index("category")["recall"]
moved = ", ".join(f"{c} ({rc[c]:+.2f})" for c in rc.index if abs(rc[c]) > 1e-9) or "none"

L = []
A = L.append
A("## 1. Prompt-engineered ticket triage\n")
A(f"Language model backend: **{llm_mod.get_llm().kind}**. Decoding is deterministic greedy (`do_sample=False`) for the real model. "
  "`classify_ticket(text, prompt)` parses the JSON, checks the label is one of the six allowed ones, and counts unparsable or invalid output as an error.\n")
A("Both prompts (`prompts/triage_zero_shot.txt`, `prompts/triage_few_shot.txt`) contain an explicit role, the task, the six allowed labels, the one-label constraint and "
  "the JSON output format; the few-shot prompt adds six worked examples (one per category). "
  f"The 600 tickets contain only {tickets['text'].nunique()} distinct texts, so disjointness was checked on the text strings: none of the six example texts occurs among the 100 evaluation tickets "
  f"(`tickets.sample(100, random_state=42)`); every category still had at least 11 unused distinct texts (minimum {min(len(v) for v in unused.values())}).\n")
A(md(pd.DataFrame(examples, columns=["category", "few-shot example text"])))
A(f"\n### Results on the same 100 tickets\n")
A(md(pd.DataFrame([["zero-shot", res0["acc"], res0["invalid"], res0["n_invalid"]], ["few-shot", res1["acc"], res1["invalid"], res1["n_invalid"]]],
                  columns=["prompt", "accuracy", "invalid-output rate", "invalid outputs"])))
for name, r in (("Zero-shot", res0), ("Few-shot", res1)):
    A(f"\n**{name}: per-class precision and recall**\n")
    A(md(r["per_class"]))
    A(f"\n**{name}: 6 by 6 confusion matrix** (rows = true category, columns = predicted; the extra column counts invalid outputs)\n")
    A(md(r["cm"]))
A(f"\n### What the few-shot examples changed\n")
A(f"Accuracy moved from {res0['acc']:.2f} to {res1['acc']:.2f} and the invalid-output rate from {res0['invalid']:.1%} to {res1['invalid']:.1%}. "
  f"Recall changed for: {moved}. "
  + ("With the deterministic stub this only shows the mechanism (example words extend the cues the stub uses); it says nothing about how a real model behaves. " if "stub" in llm_mod.get_llm().kind else "")
  + "Write your own reading of these numbers in `reports/partD_my_analysis.md` (which categories were confused, whether the examples fixed them, and why).\n")
update_section(S.REPORT, "triage", "\n".join(L))
print("section written: triage")
