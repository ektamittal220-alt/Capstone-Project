# Decision records and risk register

Each record: context (what forced a choice), decision, consequence (what it costs and gives). Edit the wording so it is yours; keep it consistent with the code.

## D1. Exclude `prep_time_min`, keep `rider_load` in the models
- **Context.** `prep_time_min` is the realised kitchen time; it is only known after the kitchen has worked. `rider_load` is the dispatch system's current count of orders on the rider and is known when an estimate is shown.
- **Decision.** The ETA and cancel-risk models use the restaurant's historical `avg_prep_min` instead of `prep_time_min`, and keep `rider_load`. The API request therefore has no `prep_time_min` field.
- **Consequence.** Slightly lower accuracy (a slow kitchen on a given day is invisible) but no leakage: the offline test error is what the live service can really achieve. `prep_time_min` is still monitored for drift as a data input.

## D2. Choose the cancellation threshold by business cost, not 0.5
- **Context.** About 6.5% of orders are cancelled. A missed cancellation costs INR 120 and an unnecessary confirmation contact costs INR 15; accuracy and a 0.5 threshold ignore this asymmetry.
- **Decision.** The threshold is the one with the lowest expected cost on training out-of-fold predictions (`models/cancel_threshold.json`), fixed before the test set was used; the API returns the flag using it.
- **Consequence.** Many flags are false alarms (low precision), which is accepted because a wasted contact is cheap. If the cost inputs change, the threshold and the oversight bands must be re-derived and the release gates re-run.

## D3. One shared `build_features`, stored inside both saved pipelines
- **Context.** Re-implementing feature code in the API is the classic source of training-serving skew; the restaurant frequency counts also come from the training data.
- **Decision.** `build_features(df, freq_counts)` is the first step (`FunctionTransformer(..., kw_args={"freq_counts": ...})`) of both pipelines, and the API only calls `pipeline.predict`; start-up refuses to run if a pipeline does not begin with it.
- **Consequence.** API and offline predictions are identical (tested to 1e-9). The price: `src/features.py` and `data/restaurants.csv` must be present wherever the pickled pipelines are loaded (also inside the Docker image), and library versions must match.

## D4. Local open-source models with deterministic fallbacks, no external API
- **Context.** The project must run for free and offline after a one-time download; a hosted model API would need a key, cost money and send customer text to a third party.
- **Decision.** Qwen2.5-0.5B-Instruct, MiniLM and a cross-encoder run locally; if one cannot load, the documented fallback (stub, TF-IDF, no re-ranker) is used and named in the report. No secret exists in the repository.
- **Consequence.** Lower language quality than a large hosted model, which is why answers are constrained to retrieved policy text, a similarity threshold refuses unsupported questions, and the judge is checked against human grades.

## D5. Prediction logs store no identifiers and no request bodies
- **Context.** Logs live longer than requests and are read by more people. Request fields (city, value, timestamps) and support questions (free text) can identify a person.
- **Decision.** The logger accepts only timestamp, model version, endpoint, prediction, confidence and latency; it has no parameter for a request body. Extra request fields are rejected by the API schema.
- **Consequence.** Debugging a single customer's request is not possible from the logs; a random per-request id (not derived from the customer) can be added if that is ever needed.

## D6. Two-level injection check plus output guard around the assistant
- **Context.** Customers (or attackers) can try to override the assistant's rules; the model can also echo personal data or links.
- **Decision.** Level 1 phrase list and level 2 classifier on input (either flags), a harm policy (self-harm gets a supportive message, threats and hate are blocked), a similarity threshold before generation, and an output guard that masks e-mails, phone and card numbers and removes non-allow-listed links.
- **Consequence.** Some legitimate messages are over-blocked (e.g. a question containing the word "system") and some rephrased attacks may still pass; the assistant has no secrets in its prompt and takes no action by itself, which limits the damage.

## Risk register

| # | Risk | Likelihood | Impact | Mitigation | Owner |
|---|---|---|---|---|---|
| R1 | Input drift (distance, weather mix) degrades the ETA | Medium | High | Weekly PSI/KS drift check; retraining rule; release gates | ML engineer |
| R2 | Cancellation model flags too many / too few orders after a behaviour change | Medium | Medium | Monitor the share of flagged orders (gauge) and recompute the cost-optimal threshold | ML engineer |
| R3 | Training-serving skew | Low | High | Shared `build_features` inside the saved pipeline; API equality test to 1e-9 | ML engineer |
| R4 | Unfair outcomes by city | Low to medium | Medium | Fairness table per release; human decides on the high-risk band; no penalties based on the score | Product owner |
| R5 | Personal data leaks through logs or answers | Low | High | Logger whitelist; output guard; schema rejects extra fields; no identifiers stored | Security lead |
| R6 | Prompt injection or harmful content reaches customers | Medium | Medium | Two-level input check, harm policy, grounded answers only, refusal threshold | Support lead |
| R7 | A tampered or untrusted model file is loaded (pickle runs code) | Low | High | Load only files built in-house; version = hash of the file; do not accept uploads | Security lead |
| R8 | Dependency or model-version mismatch breaks loading | Medium | Medium | Pinned requirements from the training environment; Docker image built from them | ML engineer |


## Part E Decisions & Risks

### 1. LLM Fallback (`PARTD_LLM=stub`) for Batch Evaluation & Docker
* **Decision:** Used `PARTD_LLM=stub` for 100-ticket batch scripts and inside the Docker container, while testing `PARTD_LLM=auto` (local Qwen model) interactively via `/docs`.
* **Why:** Running 100+ local Qwen inferences continuously on a Windows CPU caused high thermal load and multi-minute latency.
* **Risk & Mitigation:** The `stub` fallback produces simpler template answers than Qwen; mitigated by validating live generative answers interactively with `auto` and clearly documenting the fallback in `README.md`.

### 2. Custom BM25 & Text Splitter
* **Decision:** Used custom Python implementations for BM25 retrieval and text chunking instead of external libraries (`rank-bm25`, `langchain-text-splitters`).
* **Why:** Reduces dependency bloat and keeps the Docker image lightweight.

### 3. Privacy & Security Controls
* **Decision:** Enforced a strict 6-field metadata whitelist in `mlops/monitoring.py` (`PredictionLogger`), exact-host domain matching + PII regex filtering in `guardrails/output_guard.py`, and SHA-256 prefix versioning for self-trained `joblib` models in `app/serving.py`.
* **Why:** Prevents customer PII, raw queries, or secrets from leaking into logs (`logs/predictions.jsonl`) and protects against untrusted model artifacts or look-alike links.

### 4. Container Packaging (`Dockerfile`)
* **Decision:** Built a CPU-only PyTorch image running as a non-root user (`appuser`) with read-only application code (`chmod 555`) and excluded `chroma_store/` from the image build.
* **Why:** Keeps the image small, secure, and stateless; `chroma_store/` is mounted at runtime (`-v ./chroma_store:/app/chroma_store`).
