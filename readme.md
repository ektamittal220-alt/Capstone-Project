## Data Dictionary

### `orders.csv`

| Column | Meaning |
|    ---     |       ---|
| `order_id` | Unique identifier for each order. |
| `customer_id` | Identifier of the customer who placed the order; joins to `customers.csv`. |
| `restaurant_id` | Identifier of the restaurant from which the order was placed; joins to `restaurants.csv`. |
| `order_ts` | Order timestamp, stored as text in two formats: `YYYY-MM-DD HH:MM` and `DD/MM/YYYY HH:MM`. |
| `city` | City where the order was placed; contains inconsistent capitalisation, extra spaces, and the spelling variant `Bangalore`. |
| `items` | Number of items in the order. |
| `order_value_inr` | Total order value in Indian Rupees; some values are stored as text, such as `INR 1,240`. |
| `distance_km` | Distance in kilometres between the restaurant and the customer. |
| `prep_time_min` | Kitchen preparation time in minutes. |
| `rider_load` | Number of orders already assigned to the rider. |
| `weather` | Weather condition: `clear`, `rain`, `heavy_rain`, or `NA`. |
| `payment_mode` | Payment method used for the order. |
| `promo_used` | Indicator showing whether a promotion was used: `0` for no and `1` for yes. |
| `delivery_time_min` | Actual delivery time in minutes; target variable for the delivery-time (ETA) regression model in Part B, Stage 1. |
| `cancelled` | Indicator showing whether the order was cancelled: `0` for not cancelled and `1` for cancelled; target variable for the cancellation-risk classifier in Part B, Stage 2. |
| `refund_issued` | Indicator showing whether a refund was issued: `0` for no and `1` for yes;     recorded after the order outcome and must not be used as a model feature because it leaks outcome information. |


## Environment

### Backends & Tech Stack

| Component | Details |
| :--- | :--- |
| **Python Version** | `3.14.0` |
| **Operating System** | Windows 11 |
| **Compute Hardware** | CPU only (no GPU/CUDA required) |
| **API Backend** | FastAPI + Uvicorn + Pydantic |
| **Vector Database Backend** | ChromaDB (`chroma_store/`) |
| **ML & NLP Backends** | PyTorch (CPU build), Transformers, Sentence-Transformers, Scikit-learn, XGBoost, SHAP, Imbalanced-learn |

### Core Stack

| Component | Configuration / Status |
| :--- | :--- |
| **Embedding Model** | `sentence-transformers/all-MiniLM-L6-v2` (OK) |
| **Cross-Encoder / Reranker** | OK — or fallback used (`PARTD_RERANK=none`) |
| **Language Model (LLM)** | OK — or fallback used (`PARTD_LLM=stub`) *(Local CPU inference with Qwen caused high thermal load and latency across 100+ tickets)* |
| **Retrieval & Chunking** | Custom, self-contained Python implementations for BM25 lexical retrieval and text splitting/chunking (no external `rank-bm25` or `langchain-text-splitters` dependencies required) |


## Setup & Installation (Windows PowerShell)

### 1. Initial Setup (One-Time)

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1

# Core data science and ML packages
pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost shap joblib

# PyTorch (CPU version)
pip install torch --index-url https://download.pytorch.org/whl/cpu

# NLP, embeddings, and vector database
pip install transformers sentence-transformers chromadb

# API and server utilities
pip install fastapi uvicorn pydantic httpx
# Suppress Hugging Face symlink warnings
\$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"

# Run the triage script (standard mode)
\$env:PYTHONPATH="."; python scripts/partD_triage.py

# Run remaining evaluation and guardrail scripts
\$env:PYTHONPATH="."; python scripts/partD_build_index.py
\$env:PYTHONPATH="."; python scripts/partD_retrieval_eval.py
\$env:PYTHONPATH="."; python scripts/partD_assistant_eval.py
\$env:PYTHONPATH="."; python scripts/partD_guardrails.py

Note: If partD_triage.py takes too long (15+ minutes) or crashes due to low memory/slow hardware, run it in fallback mode using a lightweight stub instead of the full Qwen language model:

## Security & Privacy Design

* **Privacy-Preserving Monitoring (`mlops/monitoring.py`):** `PredictionLogger.log` strictly enforces a 6-field metadata whitelist (`logs/predictions.jsonl`). No raw request bodies, user questions, ticket/user IDs, or API keys are ever accepted or recorded.
* **Input & Output Guardrails (`guardrails/`):**
  * `guardrails/input_guard.py` filters harmful or out-of-scope prompts using policy-based refusal rules without hard-coding region-specific helpline phone numbers.
  * `guardrails/output_guard.py` acts as the final barrier before responses reach users—redacting PII via regex patterns and enforcing strict exact-host matching against a minimal `ALLOWED_DOMAINS` list so look-alike domains cannot pass.
* **Safe Model Loading (`app/llm.py`):** Models are loaded exclusively via verified public Hugging Face repository IDs (e.g., `sentence-transformers/all-MiniLM-L6-v2`). No untrusted `.pkl` or arbitrary serialized model files are ever loaded.
* **Artifact Integrity & Versioning (`app/serving.py`):** Tabular ML models loaded via `joblib` are strictly restricted to self-trained local artifacts (never external untrusted pickles), and each model's version identifier is automatically derived from the first 8 characters of its file's SHA-256 checksum.
* **Repository & Container Hygiene:** `.gitignore` prevents accidental commits of `chroma_store/`, `logs/predictions.jsonl`, `.env`, `__pycache__/`, and `.venv/`.

