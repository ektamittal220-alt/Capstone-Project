"""Part D, task 3: compare four retrievers on the 16 golden questions (rank table, Hit Rate at 3, MRR, failure analysis).

Run from the repository root (after partD_build_index.py):   PYTHONPATH=. python scripts/partD_retrieval_eval.py
Writes: data/best_retriever.json and the 'retrieval' section of reports/partD_support_assistant.md
"""
import json
import re

import pandas as pd

from app import retrieval as R
from app import settings as S
from app.llm import content_tokens
from src._reporting import md, update_section

docs = R.load_docs()
embedder = R.get_embedder([d["indexed"] for d in docs])
reranker = R.get_reranker()
retr = R.Retrievers(embedder, R.open_collection(), docs, reranker)
golden = R.load_golden()
assert len(golden) == 16
STRATS = ["dense", "bm25", "hybrid", "rerank"]
COLS = {"dense": f"(a) {embedder.label}", "bm25": "(b) BM25", "hybrid": "(c) hybrid RRF k=60",
        "rerank": "(d) hybrid + cross-encoder" if reranker else "(d) = (c) (no cross-encoder)"}

rank = {s: [] for s in STRATS}
for g in golden:
    for s in STRATS:
        ids = [d for d, _ in retr.retrieve(g["question"], s, 10)]
        rank[s].append(ids.index(g["expected_doc_id"]) + 1 if g["expected_doc_id"] in ids else None)
table = pd.DataFrame({"#": range(1, 17), "question": [g["question"][:62] for g in golden], "expected": [g["expected_doc_id"] for g in golden],
                      **{COLS[s]: [r if r else "miss" for r in rank[s]] for s in STRATS}})
hit3 = {s: sum(1 for r in rank[s] if r and r <= 3) / len(golden) for s in STRATS}
mrr = {s: sum(1 / r for r in rank[s] if r) / len(golden) for s in STRATS}
metrics = pd.DataFrame([[COLS[s], hit3[s], mrr[s]] for s in STRATS], columns=["retriever", "Hit Rate at 3", "MRR"])
print(metrics.to_string(index=False))

# ---- best retriever for answer(): highest MRR, then Hit Rate at 3, then a fixed preference order
pref = ["hybrid", "rerank", "dense", "bm25"]
best = max(STRATS, key=lambda s: (round(mrr[s], 9), round(hit3[s], 9), -pref.index(s)))
json.dump({"strategy": best, "mrr": mrr, "hit_rate_at_3": hit3, "embedding": embedder.kind}, open(S.BEST_RETRIEVER_FILE, "w"), indent=1)

# ---- failure analysis
by_id = retr.by_id


def fails(i):
    return [s for s in STRATS if rank[s][i] is None or rank[s][i] > 3]


def worst(i):
    return max((r if r else 99) for r in (rank[s][i] for s in STRATS))


bad = [i for i in range(16) if fails(i)]
chosen = sorted(bad, key=lambda i: (-len(fails(i)), -worst(i)))[:4] if bad else sorted(range(16), key=lambda i: -worst(i))[:2]
note = "" if bad else "No retriever placed an expected document outside the top 3, so the two lowest-ranked questions are analysed instead.\n"
rows, notes = [], []
for i in chosen:
    g, doc = golden[i], by_id[golden[i]["expected_doc_id"]]
    shared = sorted(set(content_tokens(g["question"])) & set(content_tokens(doc["indexed"])))
    idents = [t for t in R.tokenize(g["question"]) if re.search(r"\d", t) or t in ("zpol", "zf")]
    in_doc = [t for t in idents if t in set(R.tokenize(doc["indexed"]))]
    failing = fails(i) or [s for s in STRATS if rank[s][i] == worst(i)]
    fixers = [COLS[s] for s in STRATS if rank[s][i] and rank[s][i] <= 3]
    if in_doc and "dense" in failing:
        cause = "missing exact term: the identifier tokens (" + ", ".join(in_doc) + ") are in both the question and the document, but the embedding does not weight them"
    elif not shared:
        cause = "vocabulary mismatch: the question and the policy share no content word (a paraphrase)"
    else:
        cause = "weak overlap: the question shares only " + ", ".join(shared) + ", while other documents match more of its words"
    fix = ("fixed by " + ", ".join(fixers)) if fixers else ("no retriever fixes it; a query rewrite or an alias list (mapping the customer's words to the policy's words) would fix it")
    rows.append([i + 1, g["question"], g["expected_doc_id"], ", ".join(f"{COLS[s]}: {rank[s][i] or 'miss'}" for s in STRATS), ", ".join(shared) or "none", cause, fix])
    notes.append(f"- **Question {i + 1}** (\"{g['question']}\", expected {g['expected_doc_id']}): cause = {cause}; {fix}.")

L = ["## 3. Retrieval strategies and measurement\n",
     f"Retrievers: (a) dense cosine similarity from Chroma using **{embedder.kind}**; (b) BM25 (own implementation, k1 = 1.5, b = 0.75) over tokens from `re.findall(r\"[a-z0-9]+\", text.lower())`, "
     "so `ZPOL-GC-04` becomes `zpol, gc, 04`, returning only documents with a positive score; (c) reciprocal rank fusion of the top 10 of (a) and (b), score = 1/(60 + rank_dense) + 1/(60 + rank_bm25); "
     f"(d) the hybrid top 10 re-ordered by {reranker.kind if reranker else 'a cross-encoder (none available here, so row (d) is reported identical to row (c))'}.\n",
     "Rank at which the expected document appears (\"miss\" = not in the top 10):\n", md(table), "\n", md(metrics),
     "\nHit Rate at 3 = share of questions with the expected document in the top 3; MRR = mean of 1/rank (0 for a miss). Both are computed from the rank table above.\n",
     f"Retriever used by `answer()`: **{COLS[best]}** (highest MRR, then Hit Rate at 3).\n",
     "### Failure analysis\n", note, md(pd.DataFrame(rows, columns=["#", "question", "expected", "ranks", "shared content words", "diagnosed cause", "fix"])), "\n", "\n".join(notes),
     "\n\nThe diagnosis above is rule-based; add your own explanation in `reports/partD_my_analysis.md`.\n"]
update_section(S.REPORT, "retrieval", "\n".join(L))
print(f"best retriever: {best}; section written: retrieval")
