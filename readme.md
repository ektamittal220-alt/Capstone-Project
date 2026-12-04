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

1. `Backends & Tech Stack`
`Python version` = 3.14.0
`Operating system` = Window 11
`Compute Hardware` =  CPU only (no GPU/CUDA required)
`API Backend` = FastAPI + Uvicorn + Pydantic
`Vector Database Backend` = ChromaDB (`chroma_store/`)
`ML & NLP Backends` = PyTorch (CPU build), Transformers, Sentence-Transformers, Scikit-learn,  XGBoost, SHAP, Imbalanced-learn

2. `Core Stack` :
    `Embedding Model` = `sentence-transformers/all-MiniLM-L6-v2` (ok)
    `Cross -Encoder/Reranker` = [OK — or Fallback used (`PARTD_RERANK=none`)]
    `Language Model (LLM)` =  [OK — or Fallback used (`PARTD_LLM=stub`)(Local CPU inference with    Qwen caused high thermal load and latency across 100+ tickets)]
    `Retrieval & Chunking Implementation` =  Uses custom, self-contained Python implementations for BM25 lexical retrieval and text splitting/chunking (no external `rank-bm25` or `langchain-text-splitters` dependencies required)
    
3. `Setup &  Installation (Once) and Run Commands (Windows PowerShell)`
 python -m venv .venv 
.venv\Scripts\Activate.ps1

pip install numpy pandas scipy scikit-learn imbalanced-learn xgboost shap joblib
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install transformers sentence-transformers chromadb
pip install fastapi uvicorn pydantic httpx

$env:HF_HUB_DISABLE_SYMLINKS_WARNING="1"
$env:PYTHONPATH=".";python scripts/partD_triage.py or (if fallabck , $env:PARTD_LLM="stub" )
$env:PYTHONPATH=".";python scripts/partD_build_index.py 
$env:PYTHONPATH=".";python scripts/partD_retrieval_eval.py
$env:PYTHONPATH=".";python scripts/partD_assistant_eval.py
$env:PYTHONPATH=".";python scripts/partD_guardrails.py

`Note` - If , partD_triage.py takes too long (15+ minutes) or crashes then you only use $env:PARTD_LLM="stub" as an emergency backup instead of the real qwen language model if your computer is too slow or runs out of memory.

