"""One-time check that the free local models load on THIS machine (needs internet only the first time, to download them).

Run from the repository root:   PYTHONPATH=. python scripts/partD_check_models.py
Each line says OK or FAIL. A FAIL is not fatal: set the matching environment variable to the fallback the brief allows
    PARTD_LLM=stub      (deterministic stub instead of Qwen)
    PARTD_EMBED=tfidf   (TF-IDF vectors instead of MiniLM)
    PARTD_RERANK=none   (row (d) equals row (c))
and say so in the README. After the first successful download you can run offline with  HF_HUB_OFFLINE=1.
No API key or account is needed for any of these models.
"""
import tempfile
import time

import numpy as np

from app import retrieval as R
from app import settings as S


def step(name, fn):
    t0 = time.time()
    try:
        print(f"[OK]   {name}: {fn()}  ({time.time() - t0:.0f}s)", flush=True)
    except Exception as exc:
        print(f"[FAIL] {name}: {type(exc).__name__}: {str(exc)[:160]}", flush=True)


def embed():
    e = R.MiniLMEmbedder()
    v = e.encode(["hello world"])
    assert v.shape == (1, 384) and abs(np.linalg.norm(v[0]) - 1) < 1e-6
    return f"{S.EMBED_NAME}, dimension {v.shape[1]}, unit length"


def rerank():
    r = R.CrossEncoderReranker()
    return f"{S.RERANK_NAME}, score {r.scores('refund', ['ZPOL-RF-01: Refunds are approved within 24 hours.'])[0]:.2f}"


def llm():
    from app import llm as L
    q = L.QwenLLM()
    out = q.generate('Reply with exactly this JSON and nothing else: {"category": "refund"}', task="triage")
    return f"{S.LLM_NAME}, sample output {out[:60]!r}"


def chroma():
    docs = [{"doc_id": "ZPOL-AA-01", "text": "alpha policy", "indexed": "ZPOL-AA-01: alpha policy", "category": "AA"},
            {"doc_id": "ZPOL-BB-02", "text": "beta rule", "indexed": "ZPOL-BB-02: beta rule", "category": "BB"}]
    emb = R.TfidfEmbedder([d["indexed"] for d in docs])
    with tempfile.TemporaryDirectory() as tmp:
        col, vec = R.build_index(emb, docs, path=tmp, name="check")
        res = col.query(query_embeddings=[vec[0].tolist()], n_results=2)
        assert np.allclose(res["distances"][0], [1 - float(vec[docs.index(next(d for d in docs if d["doc_id"] == i))] @ vec[0]) for i in res["ids"][0]], atol=1e-4)
    return "ChromaDB persistent client works with cosine distance"


for name, fn in (("chromadb", chroma), ("embedding model", embed), ("cross-encoder", rerank), ("language model", llm)):
    step(name, fn)
