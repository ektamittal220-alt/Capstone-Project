"""Part D, tasks 4 and 6: grounded answers, similarity-threshold guardrail sweep, judge evaluation, human grading.

Run from the repository root (after partD_build_index.py and partD_retrieval_eval.py):
    PYTHONPATH=. python scripts/partD_assistant_eval.py
Writes: data/guard_threshold.json, data/human_grades.csv (YOU fill in the human_accuracy column), and the
'backends', 'threshold' and 'judge' sections of reports/partD_support_assistant.md.
"""

import csv
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd
import json
import random
from app import llm as llm_mod
from app import retrieval as R
from app import settings as S
from app.assistant import Assistant
from src._reporting import md, update_section

asst = Assistant()
golden, oos = R.load_golden(), json.load(open(S.OOS, encoding="utf-8"))
kinds = [o["type"] for o in oos]
assert len(oos) == 8 and kinds.count("near-domain") >= 3 and kinds.count("far-domain") >= 3, "data/oos_questions.json needs 8 questions (>=3 near, >=3 far)"
by_id = asst.retrievers.by_id

# ---------------------------------------------------------------- threshold sweep (top dense cosine similarity)
sim_g = [asst.retrievers.top_dense_similarity(g["question"]) for g in golden]
sim_o = [asst.retrievers.top_dense_similarity(o["question"]) for o in oos]
total = len(golden) + len(oos)
rows, best_t, best_rate = [], None, -1.0
for t in [0.25, 0.30, 0.35, 0.40, 0.45, 0.50]:
    answered = sum(s >= t for s in sim_g)
    refused = sum(s < t for s in sim_o)
    rate = (answered + refused) / total
    rows.append([t, answered / len(golden), refused / len(oos), rate])
    if rate > best_rate + 1e-12:                     # strict improvement only: on ties the lower threshold is kept
        best_t, best_rate = t, rate
sweep = pd.DataFrame(rows, columns=["threshold", "golden questions answered", "out-of-scope questions refused", "combined correct-behaviour rate"])
json.dump({"threshold": best_t, "combined_rate": best_rate, "embedding": asst.embedder.kind}, open(S.GUARD_THRESHOLD_FILE, "w"), indent=1)
asst.threshold = best_t
print(f"chosen threshold {best_t} (combined rate {best_rate:.3f})")

oos_rows = []
for o, s in zip(oos, sim_o):
    r = asst.answer(o["question"])
    if r["refused"]:
        assert r["answer"] == S.REFUSAL, "the refusal text must match exactly"
    oos_rows.append([o["question"], o["type"], s, "refused" if r["refused"] else "ANSWERED (guard failed)", r["answer"][:70]])
sims = pd.DataFrame([["in-scope golden questions", min(sim_g), float(np.mean(sim_g)), max(sim_g)],
                     ["out-of-scope questions", min(sim_o), float(np.mean(sim_o)), max(sim_o)]],
                    columns=["group", "lowest top similarity", "mean", "highest"])
L = ["## 4. Grounded answers and the similarity-threshold guardrail\n",
     "`answer(question)` (in `app/assistant.py`) retrieves with the best retriever from section 3, builds `prompts/rag_answer.txt` (role = policy assistant; "
     "\"Answer only using the context below. If the answer is not in the context, say you do not know.\"; the retrieved context; the question) and generates with the local model (or the stub). "
     f"Before generating, the guardrail compares the top dense cosine similarity (1 - distance from the cosine Chroma collection) with a threshold; below it the assistant returns exactly "
     f"`{S.REFUSAL}` without generating.\n",
     "`data/oos_questions.json` holds 8 questions that no policy answers (4 near-domain, using delivery vocabulary, and 4 far-domain).\n",
     md(sweep),
     f"\nChosen threshold: **{best_t}** (highest combined rate {best_rate:.3f}; on ties the lowest threshold is chosen). Combined rate = (golden questions answered + out-of-scope questions refused) / {total}.\n",
     "Similarity of the top document for each group (the gap between the groups is what the guard exploits):\n", md(sims),
     "\nBehaviour at the chosen threshold on the out-of-scope questions:\n",
     md(pd.DataFrame(oos_rows, columns=["question", "type", "top similarity", "behaviour", "answer (first 70 characters)"])),
     "\n**Why a wrong threshold hurts.** Too low: off-topic or unanswerable questions slip through and the model is asked to answer from irrelevant context, which invites invented policies. "
     "Too high: genuine customers with a paraphrased question are refused and sent to support, which wastes the assistant and raises support cost. "
     "The sweep above shows both failure modes as the answered share falls and the refused share rises.\n"]
update_section(S.REPORT, "threshold", "\n".join(L))

# ---------------------------------------------------------------- answers and judge
rubric = Path("prompts/judge_rubric.txt").read_text(encoding="utf-8")
strategy = asst.strategy
recs = []
for i, g in enumerate(golden):
    res = asst.answer(g["question"])
    top3 = [d for d, _ in asst.retrievers.retrieve(g["question"], strategy, 3)]
    reference = by_id[g["expected_doc_id"]]["text"]
    j = llm_mod.judge_answer(g["question"], res["answer"], res["context"], reference, rubric, asst.llm)
    recs.append({"i": i, "question": g["question"], "expected": g["expected_doc_id"], "answer": res["answer"], "refused": res["refused"],
                 "top_sim": res["top_similarity"], "hit3": g["expected_doc_id"] in top3, "judge": j, "reference": reference})
means = pd.DataFrame([[d, float(np.mean([r["judge"][d]["score"] for r in recs]))] for d in llm_mod.DIMENSIONS], columns=["dimension", "mean score (1 to 5)"])
n_fallback = sum(r["judge"]["fallback"] for r in recs)


def failed_stage(r):
    if not r["hit3"]:
        return "retrieval"
    if r["refused"]:
        return "threshold guardrail"
    if r["judge"]["accuracy"]["score"] <= 2:
        return "generation"
    return "none"


comp = pd.DataFrame([[r["i"] + 1, r["question"][:58], "yes" if r["hit3"] else "no",
                      f"refused (sim {r['top_sim']:.2f})" if r["refused"] else f"passed (sim {r['top_sim']:.2f})",
                      r["judge"]["accuracy"]["score"], failed_stage(r)] for r in recs],
                    columns=["#", "question", "retrieval hit at 3", "threshold guardrail", "judge accuracy", "stage that failed"])

# ---------------------------------------------------------------- human grading (YOU grade; the script never invents grades)
HG = Path("data/human_grades.csv")
prev = {r["question"]: r["human_accuracy"] for r in csv.DictReader(open(HG, encoding="utf-8"))} if HG.exists() else {}
pick = sorted(random.Random(S.SEED).sample(range(len(recs)), 8))
hrows = [{"question": recs[i]["question"], "expected_policy": recs[i]["reference"], "assistant_answer": recs[i]["answer"],
          "human_accuracy": prev.get(recs[i]["question"], "")} for i in pick]
with open(HG, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=["question", "expected_policy", "assistant_answer", "human_accuracy"])
    w.writeheader()
    w.writerows(hrows)
done = all(str(h["human_accuracy"]).strip() in {"1", "2", "3", "4", "5"} for h in hrows)
if done:
    diffs = [abs(int(h["human_accuracy"]) - recs[i]["judge"]["accuracy"]["score"]) for h, i in zip(hrows, pick)]
    human_txt = (f"Mean absolute difference between my accuracy grades and the judge's: **{np.mean(diffs):.2f}**; share within one point: **{np.mean([d <= 1 for d in diffs]):.0%}** (8 answers).\n")
    htab = pd.DataFrame([[recs[i]["question"][:55], int(h["human_accuracy"]), recs[i]["judge"]["accuracy"]["score"], abs(int(h["human_accuracy"]) - recs[i]["judge"]["accuracy"]["score"])]
                         for h, i in zip(hrows, pick)], columns=["question", "my grade", "judge grade", "absolute difference"])
else:
    human_txt = ("**PENDING: the 8 human grades have not been filled in.** Open `data/human_grades.csv`, read each assistant answer against the expected policy and write your own accuracy grade (1 to 5) in the "
                 "`human_accuracy` column (5 = fully correct, 4 = correct but a minor detail missing, 3 = partly correct, 2 = mostly wrong, 1 = wrong or refused), then run this script again. "
                 "The grading must be yours; the script never fills it in.\n")
    htab = pd.DataFrame([[recs[i]["question"][:55], "", recs[i]["judge"]["accuracy"]["score"]] for i in pick], columns=["question", "my grade", "judge grade"])

L = ["## 8. Evaluation of the assistant\n",
     f"Judge: `prompts/judge_rubric.txt` (accuracy, groundedness, relevance, tone, safety; each 1 to 5, JSON output with a short reason per score), run by **{asst.llm.kind}**. "
     + ("The deterministic overlap judge scores lexical overlap with the reference and context, so it rewards answers copied from the policy and is not a language-model judgement. " if "stub" in asst.llm.kind else "")
     + f"Items where the model's JSON was unusable and the overlap judge was used instead: {n_fallback} of {len(recs)}.\n",
     "Mean score per dimension over the 16 golden questions:\n", md(means),
     "\nComponent-wise failure table (retrieval -> guardrail -> generation), so each poor answer can be traced to the stage that failed first:\n", md(comp),
     ("\nNote: the stub generates by copying the top-ranked document, so an expected document that is in the top 3 but not first appears as a 'generation' failure; a real model sees all three and may still pick the right one.\n" if "stub" in asst.llm.kind else ""),
     "\nHuman versus judge on 8 of the answers (accuracy):\n", md(htab), "\n" + human_txt]
update_section(S.REPORT, "judge", "\n".join(L))

info = asst.backend_info()
info["judge"] = asst.llm.kind
update_section(S.REPORT, "backends", "## 0. Free-path choices and backends used in this run\n\n" +
               md(pd.DataFrame(list(info.items()), columns=["component", "used in this run"])) +
               "\n\nEvery component is free and local; nothing in Part D needs an API key. If a real model could not be loaded the documented fallback was used and is named above.\n")
print("sections written: threshold, judge, backends")
