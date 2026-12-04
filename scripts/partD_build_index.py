"""Part D, task 2: build the retrieval index (rebuilds the ChromaDB store with ONE command).

Run from the repository root:   PYTHONPATH=. python scripts/partD_build_index.py
Writes: chroma_store/ (git-ignored) and the 'index' section of reports/partD_support_assistant.md
Env: PARTD_EMBED=auto|minilm|tfidf (see app/settings.py).
"""
import sys
from pathlib import Path
sys.path.append(str(Path(__file__).resolve().parents[1]))
import numpy as np
import pandas as pd

from app import retrieval as R
from app import settings as S
from src._reporting import md, update_section

if not Path(S.HELP_CENTER).exists():
    sys.exit("data/help_center.json missing: run python data/generate_data.py first")
docs = R.load_docs()
assert len(docs) == 18, f"expected 18 documents, found {len(docs)}"
embedder = R.get_embedder([d["indexed"] for d in docs])
collection, vectors = R.build_index(embedder, docs)

# ---- index assertions: dimension, unit length, count, cosine space
assert vectors.shape == (len(docs), embedder.expected_dim), f"unexpected embedding shape {vectors.shape}"
norms = np.linalg.norm(vectors, axis=1)
assert np.all(np.abs(norms - 1.0) < 1e-6), f"vectors are not unit length: min {norms.min()}, max {norms.max()}"
assert collection.count() == len(docs)
probe = collection.query(query_embeddings=[vectors[0].tolist()], n_results=len(docs))
expected_dist = [1.0 - float(vectors[[d["doc_id"] for d in docs].index(i)] @ vectors[0]) for i in probe["ids"][0]]
assert np.allclose(probe["distances"][0], expected_dist, atol=1e-4), "collection is not using cosine distance"
print(f"index OK: {collection.count()} documents, dimension {vectors.shape[1]}, unit length (max error {np.abs(norms - 1).max():.1e}), cosine distance confirmed")

# ---- lengths and chunking
len_text = max(len(d["text"]) for d in docs)
len_idx = max(len(d["indexed"]) for d in docs)
chunks_text = [len(R.recursive_split(d["text"], 300)) for d in docs]
chunks_idx = [len(R.recursive_split(d["indexed"], 300)) for d in docs]
assert all(c == 1 for c in chunks_text + chunks_idx), "a document was split"
assert len(R.recursive_split("word " * 200, 300)) > 1 and all(len(c) <= 300 for c in R.recursive_split("word " * 200, 300))   # the splitter really splits long text

# ---- metadata-filtered query
q = "I want my money back for a cancelled order"
hits = collection.query(query_embeddings=[embedder.encode([q])[0].tolist()], n_results=3, where={"category": "RF"})
filt = pd.DataFrame({"doc_id": hits["ids"][0], "category": [m["category"] for m in hits["metadatas"][0]],
                     "similarity (1 - distance)": [1.0 - d for d in hits["distances"][0]], "document": hits["documents"][0]})
assert (filt["category"] == "RF").all()

L = ["## 2. Retrieval index\n",
     f"Corpus: `data/help_center.json`, {len(docs)} policy documents. Each is indexed as the string `\"<doc_id>: <text>\"` (for example `{docs[15]['indexed']}`) for every retriever and the threshold guardrail, "
     "because customers quote policy identifiers and the identifier is part of what they search for.\n",
     f"Embedding model: **{embedder.kind}**; the same model embeds documents and queries. Vector dimension **{vectors.shape[1]}** (asserted), every vector has unit length "
     f"(largest deviation {np.abs(norms - 1).max():.1e}, asserted within 1e-6).\n",
     "### Document lengths and chunking\n",
     md(pd.DataFrame([["policy text alone", len_text, 300, max(chunks_text)], ["indexed string \"<doc_id>: <text>\"", len_idx, 300, max(chunks_idx)]],
                     columns=["measured", "longest length (characters)", "chunk size", "most chunks in any document"])),
     f"\nA recursive character splitter with chunk size 300 leaves all {len(docs)} documents as single chunks, with or without the identifier (longest {len_text} and {len_idx} characters), so **one document = one chunk**. "
     "Splitting would only damage these policies: each one is a short, self-contained rule, and cutting it would separate a condition (an amount, a time limit) from the rule it belongs to, "
     "giving the retriever fragments that no longer answer a question on their own.\n",
     "### ChromaDB collection\n",
     f"Persisted collection `{S.COLLECTION}` in `{S.CHROMA_DIR}/` (git-ignored; rebuilt with `PYTHONPATH=. python scripts/partD_build_index.py`), created with **cosine** distance "
     "(`configuration={\"hnsw\": {\"space\": \"cosine\"}}`, falling back to `metadata={\"hnsw:space\": \"cosine\"}` on older Chroma versions); similarity = 1 - distance. "
     "A probe query confirmed the returned distances equal 1 - cosine similarity. Metadata per document: `{\"category\": <two letters after ZPOL->}`.\n",
     f"Collection count: **{collection.count()}**\n",
     f"Metadata-filtered query (`where={{\"category\": \"RF\"}}`, query: \"{q}\"):\n",
     md(filt)]
update_section(S.REPORT, "index", "\n".join(L))
print("section written: index")
