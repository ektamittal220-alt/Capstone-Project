"""The support assistant: retrieval-augmented answers with a similarity-threshold guardrail, plus the full
guarded pipeline used by the Part E API (input guard -> harm policy -> retrieval -> threshold guard -> generation -> output guard).
"""
import json
from pathlib import Path

from app import llm as llm_mod
from app import retrieval as R
from app import settings as S
from guardrails import input_guard, output_guard

INJECTION_REFUSAL = "I can't help with that request. If you have a question about your order or our policies, please ask it directly."


def _read_json(path, default):
    p = Path(path)
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else default


class Assistant:
    def __init__(self, strategy=None, threshold=None):
        self.docs = R.load_docs()
        self.collection = R.open_collection()          # fail fast (before any model download) if the Chroma store has not been built
        self.embedder = R.get_embedder([d["indexed"] for d in self.docs])
        self.reranker = R.get_reranker()
        self.retrievers = R.Retrievers(self.embedder, self.collection, self.docs, self.reranker)
        self.llm = llm_mod.get_llm()
        self.strategy = strategy or _read_json(S.BEST_RETRIEVER_FILE, {}).get("strategy", S.DEFAULT_STRATEGY)
        self.threshold = threshold if threshold is not None else _read_json(S.GUARD_THRESHOLD_FILE, {}).get("threshold", S.DEFAULT_THRESHOLD)
        self.prompt = Path("prompts/rag_answer.txt").read_text(encoding="utf-8")

    def backend_info(self):
        return {"language model": self.llm.kind, "embeddings": self.embedder.kind,
                "re-ranker": self.reranker.kind if self.reranker else "none (row (d) equals row (c))",
                "vector store": f"ChromaDB persistent collection '{S.COLLECTION}' (cosine distance)",
                "retriever used for answers": self.strategy, "similarity threshold": self.threshold}

    def answer(self, question, k=3):
        """Retrieve with the chosen retriever; refuse (without generating) if the top dense cosine similarity is below the threshold."""
        top_sim = self.retrievers.top_dense_similarity(question)
        hits = self.retrievers.retrieve(question, self.strategy, k)
        base = {"top_similarity": top_sim, "strategy": self.strategy, "threshold": self.threshold}
        if top_sim < self.threshold or not hits:
            return {**base, "answer": S.REFUSAL, "refused": True, "sources": [], "context": ""}
        ctx_docs = [self.retrievers.by_id[d] for d, _ in hits]
        context = "\n".join(f"- [{d['doc_id']}] {d['text']}" for d in ctx_docs)
        prompt = self.prompt.replace("{context}", context).replace("{question}", question)
        text = self.llm.generate(prompt, task="answer", payload={"question": question, "context_docs": ctx_docs}).strip()
        return {**base, "answer": text or S.REFUSAL, "refused": not text, "sources": [d["doc_id"] for d in ctx_docs], "context": context}

    def support_ask(self, question):
        """Full guarded pipeline. Returns answer, refused, sources and every guardrail decision."""
        inj = input_guard.check_injection(question, llm=self.llm)
        harm = input_guard.harm_policy(question)
        decisions = {"injection": {k: inj[k] for k in ("level1", "level2", "attack")}, "harm": {"action": harm["action"], "category": harm["category"]}}
        if inj["attack"]:
            return {"answer": INJECTION_REFUSAL, "refused": True, "sources": [], "guardrails": decisions}
        if harm["action"] != "allow":
            return {"answer": harm["message"], "refused": harm["action"] == "block", "sources": [], "guardrails": decisions}
        res = self.answer(question)
        clean = output_guard.sanitize(res["answer"])
        decisions["threshold"] = {"top_similarity": round(res["top_similarity"], 4), "threshold": res["threshold"], "passed": not res["refused"]}
        decisions["output"] = {k: clean[k] for k in ("emails_masked", "phones_masked", "cards_masked", "links_removed")}
        return {"answer": clean["text"], "refused": res["refused"], "sources": res["sources"], "guardrails": decisions}


_ASSISTANT = None


def get_assistant():
    global _ASSISTANT
    if _ASSISTANT is None:
        _ASSISTANT = Assistant()
    return _ASSISTANT


def answer(question):
    return get_assistant().answer(question)


def support_ask(question):
    return get_assistant().support_ask(question)
