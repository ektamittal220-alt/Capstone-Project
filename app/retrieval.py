"""Retrieval layer: corpus, embeddings, ChromaDB index, BM25, reciprocal rank fusion and cross-encoder re-ranking.

One help-centre document = one chunk, indexed as the string "<doc_id>: <text>" for EVERY retriever and the guardrail,
because customers quote policy identifiers (ZPOL-GC-04, ZF-330) and the identifier is part of what they search for.
"""
import json
import math
import re
from collections import Counter

import numpy as np

from app import settings as S

_TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """Split on anything that is not a letter or digit: ZPOL-GC-04 -> zpol, gc, 04 (a whitespace split would keep it whole)."""
    return _TOKEN.findall(text.lower())


def load_docs(path=S.HELP_CENTER):
    docs = []
    for d in json.load(open(path, encoding="utf-8")):
        docs.append({"doc_id": d["doc_id"], "text": d["text"], "indexed": f"{d['doc_id']}: {d['text']}",
                     "category": d["doc_id"].split("-")[1]})            # the two letters after ZPOL-
    assert len({d["doc_id"] for d in docs}) == len(docs), "duplicate doc_id"
    return docs


def load_golden(path=S.GOLDEN):
    return json.load(open(path, encoding="utf-8"))


def recursive_split(text, chunk_size=300, separators=("\n\n", "\n", " ", "")):
    """Recursive character splitter: try the coarsest separator first, merge pieces up to chunk_size,
    recurse with finer separators for pieces that are still too long."""
    if len(text) <= chunk_size:
        return [text]
    sep = next((s for s in separators if s == "" or s in text), "")
    rest = separators[separators.index(sep) + 1:]
    parts = list(text) if sep == "" else text.split(sep)
    chunks, cur = [], ""
    for p in parts:
        cand = p if not cur else cur + sep + p
        if len(cand) <= chunk_size:
            cur = cand
            continue
        if cur:
            chunks.append(cur)
        if len(p) > chunk_size and rest:
            chunks.extend(recursive_split(p, chunk_size, rest))
            cur = ""
        else:
            cur = p
    if cur:
        chunks.append(cur)
    return chunks


# ------------------------------------------------------------------------------------------ embedders
class MiniLMEmbedder:
    kind = "sentence-transformers all-MiniLM-L6-v2 (normalised embeddings)"
    label = "dense (MiniLM)"
    expected_dim = 384

    def __init__(self):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(S.EMBED_NAME)

    def encode(self, texts):
        v = self.model.encode(list(texts), normalize_embeddings=True, convert_to_numpy=True, show_progress_bar=False)
        return np.asarray(v, dtype=np.float64)


class TfidfEmbedder:
    kind = "TF-IDF vectors with cosine similarity (the brief's fallback, NOT a neural embedding)"
    label = "dense stand-in (TF-IDF)"

    def __init__(self, corpus_texts):
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", lowercase=True, sublinear_tf=True).fit(list(corpus_texts))
        self.expected_dim = len(self.vec.vocabulary_)

    def encode(self, texts):
        return self.vec.transform(list(texts)).toarray().astype(np.float64)       # L2-normalised rows (zero row if no known word)


def get_embedder(corpus_texts):
    mode = S.choice("PARTD_EMBED", ("auto", "minilm", "tfidf"))
    if mode == "tfidf":
        return TfidfEmbedder(corpus_texts)
    try:
        return MiniLMEmbedder()
    except Exception as exc:
        if mode == "minilm":
            raise
        print(f"[embed] could not load {S.EMBED_NAME} ({type(exc).__name__}); using TF-IDF vectors instead", flush=True)
        return TfidfEmbedder(corpus_texts)


class CrossEncoderReranker:
    kind = f"{S.RERANK_NAME} (cross-encoder)"

    def __init__(self):
        from sentence_transformers import CrossEncoder
        self.model = CrossEncoder(S.RERANK_NAME)

    def scores(self, query, texts):
        return [float(s) for s in self.model.predict([(query, t) for t in texts], show_progress_bar=False)]


def get_reranker():
    mode = S.choice("PARTD_RERANK", ("auto", "cross", "none"))
    if mode == "none":
        return None
    try:
        return CrossEncoderReranker()
    except Exception as exc:
        if mode == "cross":
            raise
        print(f"[rerank] could not load {S.RERANK_NAME} ({type(exc).__name__}); row (d) will equal row (c)", flush=True)
        return None


# ------------------------------------------------------------------------------------------ ChromaDB
def _client(path):
    import chromadb
    try:
        from chromadb.config import Settings
        return chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
    except Exception:
        return chromadb.PersistentClient(path=path)


def build_index(embedder, docs, path=S.CHROMA_DIR, name=S.COLLECTION):
    """(Re)build the persisted collection with COSINE distance (Chroma's default is squared Euclidean)."""
    client = _client(path)
    try:
        client.delete_collection(name)
    except Exception:
        pass
    try:
        col = client.create_collection(name=name, configuration={"hnsw": {"space": "cosine"}}, embedding_function=None)
    except Exception:
        col = client.create_collection(name=name, metadata={"hnsw:space": "cosine"}, embedding_function=None)
    vectors = embedder.encode([d["indexed"] for d in docs])
    col.add(ids=[d["doc_id"] for d in docs], embeddings=vectors.tolist(), documents=[d["indexed"] for d in docs],
            metadatas=[{"category": d["category"]} for d in docs])
    return col, vectors


def open_collection(path=S.CHROMA_DIR, name=S.COLLECTION):
    try:
        return _client(path).get_collection(name=name, embedding_function=None)
    except Exception as exc:
        raise RuntimeError("Chroma collection not found: run  PYTHONPATH=. python scripts/partD_build_index.py  first") from exc


# ------------------------------------------------------------------------------------------ BM25 (own implementation)
class BM25:
    """Okapi BM25: term frequency with saturation (k1), inverse document frequency, and length normalisation (b)."""

    def __init__(self, tokenized_docs, k1=1.5, b=0.75):
        self.docs, self.k1, self.b = tokenized_docs, k1, b
        self.n = len(tokenized_docs)
        self.avgdl = sum(len(d) for d in tokenized_docs) / self.n
        df = Counter(t for d in tokenized_docs for t in set(d))
        self.idf = {t: math.log((self.n - f + 0.5) / (f + 0.5) + 1.0) for t, f in df.items()}    # always positive
        self.tf = [Counter(d) for d in tokenized_docs]

    def scores(self, query_tokens):
        out = np.zeros(self.n)
        for i, d in enumerate(self.docs):
            norm = self.k1 * (1 - self.b + self.b * len(d) / self.avgdl)
            for t in set(query_tokens):
                f = self.tf[i].get(t, 0)
                if f:
                    out[i] += self.idf[t] * f * (self.k1 + 1) / (f + norm)
        return out


# ------------------------------------------------------------------------------------------ the four retrievers
class Retrievers:
    STRATEGIES = ("dense", "bm25", "hybrid", "rerank")

    def __init__(self, embedder, collection, docs, reranker=None):
        self.emb, self.col, self.docs, self.reranker = embedder, collection, docs, reranker
        self.by_id = {d["doc_id"]: d for d in docs}
        self.bm25_index = BM25([tokenize(d["indexed"]) for d in docs])

    def dense(self, query, k=S.TOP_K, where=None):
        """(a) cosine similarity from the Chroma collection: similarity = 1 - distance."""
        v = self.emb.encode([query])[0]
        if not np.any(v):
            return []
        kw = {"where": where} if where else {}
        res = self.col.query(query_embeddings=[v.tolist()], n_results=min(k, self.col.count()), **kw)
        return [(i, 1.0 - float(d)) for i, d in zip(res["ids"][0], res["distances"][0])]

    def bm25(self, query, k=S.TOP_K):
        """(b) BM25 over letter-and-digit tokens; only documents with a positive score are returned."""
        sc = self.bm25_index.scores(tokenize(query))
        order = [i for i in np.argsort(-sc, kind="stable") if sc[i] > 0][:k]
        return [(self.docs[i]["doc_id"], float(sc[i])) for i in order]

    def hybrid(self, query, k=S.TOP_K, rrf_k=S.RRF_K):
        """(c) reciprocal rank fusion of the top 10 of each: 1/(k + rank_dense) + 1/(k + rank_bm25)."""
        score = {}
        for ranking in (self.dense(query, 10), self.bm25(query, 10)):
            for rank, (doc_id, _) in enumerate(ranking, start=1):
                score[doc_id] = score.get(doc_id, 0.0) + 1.0 / (rrf_k + rank)
        order = sorted(score, key=lambda d: (-score[d], [x["doc_id"] for x in self.docs].index(d)))
        return [(d, score[d]) for d in order[:k]]

    def rerank(self, query, k=S.TOP_K):
        """(d) the hybrid top 10 re-ordered by a cross-encoder (identical to (c) if no cross-encoder is available)."""
        cand = self.hybrid(query, 10)
        if self.reranker is None or not cand:
            return cand[:k]
        sc = self.reranker.scores(query, [self.by_id[d]["indexed"] for d, _ in cand])
        order = sorted(range(len(cand)), key=lambda i: -sc[i])
        return [(cand[i][0], sc[i]) for i in order][:k]

    def retrieve(self, query, strategy="hybrid", k=S.TOP_K):
        return getattr(self, strategy)(query, k)

    def top_dense_similarity(self, query):
        r = self.dense(query, 1)
        return r[0][1] if r else 0.0
