# Legal Contract Risk Analyzer — Project Summary

---

## 1. What This Project Does

The **Legal Contract Risk Analyzer** is a production-grade AI system that accepts legal contracts (PDF or DOCX), extracts and processes the text, identifies risky clauses using a Retrieval-Augmented Generation (RAG) pipeline, and produces structured, explainable risk analysis — all grounded strictly in the source document to prevent hallucination.

A user uploads a contract through a React frontend. The backend parses it, chunks and embeds it into a vector database, retrieves the most relevant clauses for each risk category, passes them through an LLM, validates the output against guardrails, and returns a structured JSON result with clause type, risk level, explanation, suggested fix, and confidence score for every identified issue.

The system is also capable of running on a fine-tuned model — one specifically trained on real legal contract data — making it more accurate, cheaper to run, and faster than relying on a general-purpose LLM alone.

---

## 2. Complete End-to-End Flow

```
User uploads PDF / DOCX
        │
        ▼
  [utils.py] Document Parsing
  PyMuPDF (PDF) / python-docx (DOCX)
  Clean text, normalize whitespace
        │
        ▼
  [rag_pipeline.py] Chunking + Embedding
  LlamaIndex splits text into 512-token chunks with 50-token overlap
  HuggingFace sentence-transformers/all-mpnet-base-v2 generates embeddings
  Stored in Qdrant (production) or FAISS (development)
        │
        ▼
  [orchestration.py] LangGraph Workflow
  Node 1: parse_node      — validate document text
  Node 2: chunk_embed     — ingest into vector store
  Node 3: retrieve_node   — top-k retrieval per clause category
  Node 4: analyze_node    — LLM generates structured JSON
  Node 5: validate_node   — guardrails check
  Node 6: retry_node      — conditional retry if confidence low
        │
        ▼
  [guardrails.py] Validation + Grounding
  JSON schema check (all required fields present)
  Grounding check (clause text must exist in retrieved context, rapidfuzz ≥ 80%)
  Confidence threshold filter (reject outputs below threshold)
  Hallucination rejection
        │
        ▼
  [main.py] FastAPI Response
  Returns AnalysisResult JSON: issues list, risk scores, grounding flag
        │
        ▼
  React Frontend displays:
  Risk score gauge, clause cards, risk badges, explanations, suggested fixes
```

---

## 3. Why We Use RAG

RAG (Retrieval-Augmented Generation) is used because:

- **Contracts are long.** A typical contract can be 20–80+ pages. Feeding the entire document into an LLM context window is expensive and often exceeds the context limit.
- **Grounding is mandatory.** The LLM must only reason about what is actually written in the contract — not hallucinate terms. By passing only retrieved chunks as context, we strictly enforce this.
- **Targeted retrieval.** Each clause category (Liability, Indemnification, Termination, etc.) has a dedicated query. The retriever fetches only the top-k most relevant chunks for each query, ensuring focused analysis.
- **Cost efficiency.** Retrieving 5–10 relevant chunks per query is dramatically cheaper than processing the full document for every question.

**Which RAG framework:** [LlamaIndex](https://www.llamaindex.ai/) — chosen for its first-class document understanding, flexible node parsing, metadata-aware chunking, and native integration with both Qdrant and FAISS.

**Embedding model:** `sentence-transformers/all-mpnet-base-v2` — a strong general-purpose bi-encoder that balances quality and speed, runs locally (no API cost), and produces 768-dimensional vectors well-suited for semantic similarity in legal text.

---

## 4. Why We Fine-Tune

Fine-tuning is applied on top of RAG for the following reasons:

| Reason | Detail |
|--------|--------|
| **Domain specificity** | General-purpose LLMs have broad legal knowledge but are not calibrated to commercial contract risk classification (LIABILITY vs. INDEMNIFICATION, CRITICAL vs. HIGH). Fine-tuning sharpens these distinctions. |
| **Reduced hallucination** | A model trained exclusively on legal clause → risk analysis pairs learns to stay grounded in clause text rather than generating generic legal advice. |
| **Lower inference cost** | A fine-tuned 7B model can replace GPT-4 for clause analysis, cutting per-query costs by 10–50×. |
| **Faster inference** | Smaller quantized fine-tuned model runs locally with sub-second latency vs. network round-trips to a hosted API. |
| **Better JSON compliance** | The model is trained on instruction-following prompts that always produce the required JSON schema, reducing validation failures. |

---

## 5. Fine-Tuning — Parameters and Choices

### Base Model
- **Primary:** `mistralai/Mistral-7B-Instruct-v0.2` — instruction-tuned 7B model, strong legal reasoning, fits in 10 GB VRAM with 4-bit quantization
- **Demo fallback:** `microsoft/phi-2` — 2.7B model for environments with limited VRAM (e.g., free Colab T4)

### Quantization (QLoRA)
| Setting | Value | Why |
|---------|-------|-----|
| Quantization | 4-bit NF4 | Reduces model memory from ~14 GB to ~4–5 GB without significant quality loss |
| Double quantization | Enabled | Further reduces memory by quantizing the quantization constants |
| Compute dtype | bfloat16 / float16 | Half-precision compute on the dequantized values |

### LoRA Configuration
| Parameter | Value | Why |
|-----------|-------|-----|
| `lora_r` | 16 | Rank of the update matrices — larger rank = more expressiveness, higher memory |
| `lora_alpha` | 32 | Scaling factor (alpha/r = 2 is standard, gives stable gradients) |
| `lora_dropout` | 0.05 | Light dropout to prevent overfitting on small datasets |
| `target_modules` | q_proj, v_proj, k_proj, o_proj | All attention projection layers — sufficient to capture domain shift |
| `bias` | none | No bias training — keeps adapter small |

### Training Hyperparameters
| Parameter | Value | Why |
|-----------|-------|-----|
| `num_train_epochs` | 2 | Enough to converge on legal domain without overfitting |
| `per_device_train_batch_size` | 2 | Small batch to fit in GPU memory with long sequences |
| `gradient_accumulation_steps` | 4 | Effective batch size = 8 without increasing memory |
| `learning_rate` | 1e-4 | Standard QLoRA learning rate — lower than full fine-tuning |
| `max_seq_length` | 1024 | Covers most clause + analysis pairs; longer = more memory |
| `lr_scheduler` | cosine | Smooth decay, prevents sharp loss spikes at end of training |
| `warmup_ratio` | 0.03 | 3% warmup steps — avoids instability at start of training |
| `optimizer` | paged_adamw_32bit | Memory-efficient AdamW, designed for QLoRA |
| `gradient_checkpointing` | True | Trades compute for memory — essential for 7B on 16 GB GPU |

### Training Data
- **Source:** CUAD (Contract Understanding Atticus Dataset) — 510 real commercial contracts in `.txt` format
- **Processing pipeline:** `build_dataset.py` → clean text → section segmentation → clause extraction → deduplication → LLM labeling (OpenAI GPT-4o-mini) → JSON dataset
- **Format:** `{"input": "Analyze this clause: <text>", "output": {clause_type, risk_level, explanation, suggested_fix, confidence_score}}`
- **Fallback:** Synthetic dataset (200 samples) generated from 13 hand-crafted legal clause templates if no real data is available

---

## 6. Dataset Pipeline (`build_dataset.py`)

The dataset builder processes raw CUAD `.txt` contract files into a labeled fine-tuning dataset:

### Pipeline Steps
1. **Load** — read all `.txt` files from `backend/dataset/`
2. **Clean** — remove headers/footers, page numbers, `[ * * * ]` placeholders, normalize whitespace
3. **Section segmentation** — split on numbered headings (`1.`, `2.1`) and uppercase headings (`TERMINATION`, `CONFIDENTIALITY`)
4. **Clause extraction** — split sections by paragraph breaks, sentence boundaries, `(a)/(b)` markers; filter clauses < 40 words
5. **Noise filter** — discard clauses with excessive special characters (addresses, signatures)
6. **Deduplication** (BEFORE labeling) — rapidfuzz similarity ≥ 90 removes near-duplicate clauses, saving API cost
7. **Hash-based caching** — SHA-256 hash of each clause checked against `_label_cache.json`; already-labeled clauses are never re-sent to the API
8. **LLM labeling** — OpenAI `gpt-4o-mini` via parallel `ThreadPoolExecutor` (4 workers) with exponential backoff and per-call timeout
9. **Validation** — JSON schema check, confidence ≥ 0.60 filter, required fields check
10. **Early stop** — halt after 2000 accepted samples to control cost
11. **Save** — intermediate extracted clauses, labeled dataset, train/val/test splits, 20-sample manual review export, quality distribution report

### Key Constants
| Constant | Value | Purpose |
|----------|-------|---------|
| `MIN_CLAUSE_WORDS` | 40 | Filter out stub clauses |
| `MAX_CLAUSE_WORDS` | 200 | Truncate at sentence boundary |
| `DEDUP_THRESHOLD` | 90 | Similarity cutoff for deduplication |
| `CONFIDENCE_MIN` | 0.60 | Minimum LLM confidence to accept a label |
| `EARLY_STOP_LIMIT` | 2000 | Max labeled samples per run |
| `API_WORKERS` | 4 | Parallel threads for OpenAI calls |
| `max_clauses_per_file` | 5 (CLI default) | Cap clauses sampled per contract |

---

## 7. Orchestration — LangGraph

**Why LangGraph:** LangGraph is used as the workflow engine because contract analysis is not a single LLM call — it is a stateful, multi-step process that requires conditional branching, retries, and shared state across nodes.

**Graph structure:**
```
parse_node → chunk_embed_node → retrieve_node → analyze_node → validate_node
                                     ↑                               │
                                     │                         [confidence OK?]
                                retry_node ←──────── NO (max 2 retries)
                                                            │
                                                      YES → END
```

Each node receives and returns a typed `WorkflowState` (TypedDict), which carries: document text, chunks, embeddings, retrieved chunks, analysis result, errors, retry count, and confidence threshold. This shared state eliminates the need to pass parameters through function chains and makes the workflow inspectable and debuggable.

---

## 8. Guardrails

Guardrails are mandatory and run after every LLM output before it is returned to the user:

| Guardrail | Mechanism | Why |
|-----------|-----------|-----|
| **JSON schema validation** | Check all required fields are present and correctly typed | LLMs occasionally produce malformed output |
| **Grounding enforcement** | rapidfuzz token_sort_ratio ≥ 80% — clause text must appear in retrieved context | Prevents hallucinated clause text |
| **Confidence thresholding** | Outputs below threshold are flagged or trigger a retry | Low-confidence outputs are unreliable |
| **Hallucination indicators** | Reject outputs containing phrases like "as per my knowledge", "I believe", "in general" | These indicate the model is not grounding in context |

---

## 9. Evaluation — RAGAS + MLflow

**Why RAGAS:** RAGAS (Retrieval Augmented Generation Assessment) provides automated, reference-free metrics specifically designed for RAG systems — evaluating both the retrieval quality and generation faithfulness.

| Metric | Measures |
|--------|----------|
| **Faithfulness** | Are claims in the answer supported by the retrieved context? |
| **Context Precision** | Are the retrieved chunks relevant to the query? |
| **Context Recall** | Does the retrieval cover all necessary information? |
| **Answer Relevancy** | Is the generated answer relevant to the question? |

**MLflow** is used to track experiment runs, log metrics, and compare configurations across runs. This is critical during fine-tuning iterations to understand which hyperparameter combinations produce better clause classification.

---

## 10. Latency, Token Cost, and Performance

### Latency Management
| Strategy | Implementation |
|----------|---------------|
| **Local embeddings** | `all-mpnet-base-v2` runs on-device — no embedding API call latency |
| **Vector retrieval** | Qdrant ANN search returns top-k in milliseconds even for large corpora |
| **Chunking** | 512-token chunks with 50-token overlap means each chunk processes quickly |
| **FAISS in dev** | In-memory FAISS index for local development — no network overhead |
| **Fine-tuned model** | Local quantized model eliminates API round-trips for inference |

### Token Cost Reduction
| Strategy | Impact |
|----------|--------|
| **RAG instead of full-doc LLM** | Only 5–10 relevant chunks sent per query, not the entire contract |
| **Hash-based clause cache** | Identical clauses across contracts are labeled once and reused |
| **Deduplication before labeling** | Near-duplicate clauses removed before any API call is made |
| **Early stop limit** | Hard cap of 2000 samples per dataset build run |
| **max_clauses_per_file = 5** | At most 5 clauses sampled per contract file |
| **gpt-4o-mini for labeling** | Cheapest capable OpenAI model used for dataset construction |
| **Fine-tuned local model** | After fine-tuning, inference moves off the API entirely |

### Parallelization
- **Dataset building:** `ThreadPoolExecutor` with **4 workers** (`API_WORKERS = 4`) parallelizes OpenAI API calls across clauses, reducing dataset build time by ~4×
- **Retry strategy:** Exponential backoff (`base_delay × 2^attempt`) on rate limit errors — avoids hammering the API and triggering cascading failures
- **API timeout:** Hard per-call timeout prevents hung threads from blocking the executor

---

## 11. Tech Stack — Full List

### Backend
| Technology | Version | Role |
|-----------|---------|------|
| **FastAPI** | 0.115.0 | REST API framework — async, high performance, automatic OpenAPI docs |
| **Uvicorn** | 0.30.6 | ASGI server for FastAPI |
| **Pydantic** | 2.9.2 | Data validation and settings management |
| **python-multipart** | 0.0.9 | File upload handling |

### Document Processing
| Technology | Version | Role |
|-----------|---------|------|
| **PyMuPDF (fitz)** | 1.24.10 | PDF parsing — extracts text, handles complex layouts |
| **python-docx** | 1.1.2 | DOCX parsing |

### RAG Pipeline
| Technology | Version | Role |
|-----------|---------|------|
| **LlamaIndex** | 0.11.14 | RAG framework — document ingestion, chunking, retrieval |
| **llama-index-core** | 0.11.14 | Core node parsing and vector indexing |
| **llama-index-vector-stores-qdrant** | 0.3.3 | Qdrant integration for LlamaIndex |
| **llama-index-embeddings-huggingface** | 0.3.1 | HuggingFace embeddings inside LlamaIndex |
| **sentence-transformers** | 3.2.1 | `all-mpnet-base-v2` embedding model |
| **Qdrant** | 1.11.3 | Production vector database — persistent, scalable |
| **FAISS** | 1.9.0 | In-memory vector search for local development |

### Orchestration
| Technology | Version | Role |
|-----------|---------|------|
| **LangGraph** | 0.2.39 | Stateful workflow graph — nodes, edges, conditional branching |
| **LangChain** | 0.3.7 | LLM abstractions used by LangGraph |
| **langchain-core** | 0.3.15 | Core LangChain primitives |

### LLM / Model Layer
| Technology | Version | Role |
|-----------|---------|------|
| **Transformers** | 4.45.2 | Load and run HuggingFace models |
| **PEFT** | 0.13.2 | LoRA adapter training and loading |
| **TRL** | 0.11.4 | SFTTrainer for supervised fine-tuning |
| **BitsAndBytes** | 0.42.0 | 4-bit NF4 quantization (QLoRA) |
| **Accelerate** | 1.0.1 | Multi-GPU / mixed precision training |
| **PyTorch** | 2.5.0 | Deep learning backend |

### Dataset Building
| Technology | Version | Role |
|-----------|---------|------|
| **OpenAI SDK** | 1.51.0 | GPT-4o-mini API calls for LLM labeling |
| **tqdm** | 4.66.5 | Progress bars during dataset processing |
| **rapidfuzz** | 3.10.0 | Fast fuzzy string matching for deduplication and grounding |
| **datasets** | 3.0.2 | HuggingFace Dataset format for fine-tuning |

### Evaluation
| Technology | Version | Role |
|-----------|---------|------|
| **RAGAS** | 0.2.1 | RAG evaluation — faithfulness, context precision, recall, relevancy |
| **MLflow** | 2.17.0 | Experiment tracking, metric logging, model registry |

### Utilities
| Technology | Version | Role |
|-----------|---------|------|
| **NumPy** | 1.26.4 | Array operations |
| **pandas** | 2.2.3 | Dataset manipulation, quality reports |
| **scikit-learn** | 1.5.2 | Train/val/test splitting, metrics |
| **python-dotenv** | 1.0.1 | Load `.env` configuration |
| **httpx** | 0.27.2 | Async HTTP client |

### Frontend
| Technology | Role |
|-----------|------|
| **React 18** | UI framework |
| **react-dropzone** | Drag-and-drop file upload |
| **CSS custom properties** | Design system with dark/light theming |

### Infrastructure
| Technology | Role |
|-----------|------|
| **Docker** | Container packaging for backend and frontend |
| **Docker Compose** | Multi-service orchestration (backend, Qdrant, MLflow, frontend) |
| **Qdrant Cloud / self-hosted** | Production vector store |
| **Vercel / Netlify** | Frontend deployment |
| **AWS / GCP / Railway** | Backend deployment target |

---

## 12. Why Each Key Technology Was Chosen

| Technology | Why This One Specifically |
|-----------|--------------------------|
| **LlamaIndex (not bare LangChain)** | LlamaIndex has first-class document understanding — its node parser, metadata-aware chunking, and retriever APIs are purpose-built for document RAG, whereas LangChain's document loaders are more generic. LangGraph is kept only for workflow orchestration. |
| **LangGraph (not Airflow / Prefect)** | LangGraph is designed for LLM workflows with shared state and conditional edges. It natively understands retry logic and branching based on LLM outputs — features that general workflow engines lack. |
| **Qdrant (not Pinecone / Weaviate)** | Qdrant is open-source, self-hostable, supports payload filtering, and has excellent Python client support. It can run locally in Docker during development and scale to cloud in production — no vendor lock-in. |
| **FAISS** | Zero-cost, zero-latency in-memory vector search for local development — eliminates the need to run Qdrant during testing. |
| **Mistral-7B-Instruct** | Strong instruction-following, competitive with GPT-3.5 on legal tasks, fits in 10 GB VRAM with 4-bit quantization, and has a permissive license for commercial use. |
| **QLoRA (not full fine-tuning)** | Full fine-tuning a 7B model requires 80+ GB VRAM. QLoRA (4-bit + LoRA) reduces this to ~10 GB, making fine-tuning possible on a single consumer GPU or Colab T4/A100. |
| **GPT-4o-mini (dataset labeling)** | High-quality legal reasoning at the lowest OpenAI API cost — ideal for generating the ground-truth labels in the training dataset where volume matters. |
| **rapidfuzz** | Fastest fuzzy matching library in Python (Rust core). Used in two places: deduplication (clause similarity) and grounding validation (verify clause text exists in retrieved context). Orders of magnitude faster than difflib. |
| **RAGAS** | The only evaluation framework specifically designed for RAG systems. Provides automated, reference-free metrics without needing human-annotated ground truth for every query. |
| **MLflow** | Open-source, self-hostable experiment tracker. Logs hyperparameters, metrics, and artifacts per training run, making it easy to compare QLoRA configurations without relying on paid services like W&B. |

---

## 13. Agents

This project does not use autonomous agents in the traditional sense (no tool-calling loops). Instead, it uses a **deterministic stateful graph** (LangGraph) where each node has a fixed responsibility. This is a deliberate design choice:

- Agents that self-direct are harder to audit in a legal context where explainability is critical
- Every step in the LangGraph is inspectable, logged, and bounded
- The only "agent-like" behavior is the **retry loop**: if the validate_node detects low confidence or ungrounded output, the graph edges route back to retrieve_node with a tightened confidence threshold — up to 2 times

---

## 14. How Hallucination Is Prevented

1. **RAG grounding** — the LLM only sees retrieved chunks, not the full document or its own priors
2. **Explicit prompt instruction** — system prompt states: *"Base every decision solely on the clause text provided. Do not infer terms not present."*
3. **Grounding check in guardrails** — rapidfuzz verifies that the `clause_text` field in the output actually appears in the retrieved context (similarity ≥ 80%)
4. **Hallucination phrase detection** — outputs containing phrases like "I believe" or "in general" are rejected
5. **Confidence filtering** — low-confidence outputs are retried or flagged, not silently passed through

---

## 15. File Structure Reference

```
Legal-ContractRisk-Analyzer/
├── backend/
│   ├── main.py              # FastAPI app, endpoints, lifespan
│   ├── config.py            # Pydantic settings, env vars
│   ├── models.py            # All Pydantic models + TypedDicts
│   ├── utils.py             # PDF/DOCX parsing, text cleaning
│   ├── rag_pipeline.py      # LlamaIndex RAG (ingest, embed, retrieve)
│   ├── orchestration.py     # LangGraph stateful workflow
│   ├── guardrails.py        # Schema + grounding + confidence validation
│   ├── evaluation.py        # RAGAS metrics + MLflow logging
│   ├── finetuning.py        # QLoRA fine-tuning pipeline (local/server)
│   ├── finetuning.ipynb     # Google Colab version of fine-tuning
│   ├── build_dataset.py     # CUAD → labeled fine-tuning dataset
│   ├── requirements.txt     # All Python dependencies
│   └── dataset/             # Raw .txt contract files (CUAD)
│       └── processed/       # Output: train.json, val.json, test.json
├── frontend/
│   ├── src/
│   │   ├── App.js
│   │   ├── components/
│   │   │   ├── FileUpload.js
│   │   │   ├── RiskSummary.js
│   │   │   ├── ClauseCard.js
│   │   │   └── RiskBadge.js
│   │   └── styles/App.css
│   └── package.json
├── docker-compose.yml       # backend + qdrant + mlflow + frontend
├── Dockerfile.backend
└── PROJECT_SUMMARY.md       # This file
```
