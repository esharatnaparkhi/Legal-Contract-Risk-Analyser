# Legal Contract Risk Analyzer

An AI-powered legal contract risk analysis system that identifies risks in PDF and DOCX contracts using Retrieval-Augmented Generation (RAG), LangGraph orchestration, and HuggingFace models.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                     React Frontend (Port 3000)               │
│     FileUpload → RiskSummary → ClauseCard × N                │
└──────────────────────────┬──────────────────────────────────┘
                           │ POST /analyze (multipart)
┌──────────────────────────▼──────────────────────────────────┐
│                   FastAPI Backend (Port 8000)                 │
│  /analyze  /health  /evaluation/run  /query  /stats          │
└──────────────────────────┬──────────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────────┐
│               LangGraph Orchestration (orchestration.py)      │
│                                                               │
│  parse_node → chunk_and_embed_node → retrieve_node           │
│      → analyze_node → validate_node                           │
│                │                                              │
│         (retry if low confidence, max 2 retries)             │
└──────┬──────────────────────────┬───────────────────────────┘
       │                          │
┌──────▼──────┐         ┌────────▼────────┐
│  LlamaIndex  │         │   HuggingFace   │
│  RAG Pipeline│         │   LLM Analysis  │
│              │         │                 │
│ FAISS (dev)  │         │ Mistral-7B /    │
│ Qdrant (prod)│         │ Fine-tuned LoRA │
└──────┬──────┘         └────────┬────────┘
       │                          │
┌──────▼──────────────────────────▼───────────────────────────┐
│                  Guardrails Validator                          │
│   Schema validation → Grounding check → Confidence filter     │
└──────────────────────────────────────────────────────────────┘
```

## File Structure

```
Legal-ContractRisk-Analyzer/
├── backend/
│   ├── main.py              # FastAPI app with lifespan management
│   ├── config.py            # Pydantic Settings with env var loading
│   ├── models.py            # Pydantic models + LangGraph TypedDict state
│   ├── orchestration.py     # LangGraph workflow (SEPARATE)
│   ├── rag_pipeline.py      # LlamaIndex RAG (FAISS + Qdrant)
│   ├── guardrails.py        # Validation + fuzzy grounding checks
│   ├── evaluation.py        # RAGAS evaluation + MLflow logging
│   ├── finetuning.py        # LoRA/QLoRA fine-tuning (SEPARATE)
│   ├── utils.py             # PyMuPDF + python-docx parsers
│   └── requirements.txt
├── frontend/
│   ├── package.json
│   ├── public/index.html
│   └── src/
│       ├── App.js
│       ├── components/
│       │   ├── FileUpload.js   # Drag-and-drop with react-dropzone
│       │   ├── RiskSummary.js  # SVG gauge + metrics grid
│       │   ├── ClauseCard.js   # Expandable issue cards
│       │   └── RiskBadge.js    # Color-coded risk level badges
│       └── styles/App.css      # Dark theme + responsive layout
├── docker-compose.yml
├── Dockerfile.backend
└── README.md
```

## Quick Start

### Option 1: Docker Compose (Recommended)

```bash
# Start all services (backend, qdrant, frontend, mlflow)
docker compose up -d

# View logs
docker compose logs -f backend

# Access the UI
open http://localhost:3000

# API docs
open http://localhost:8000/docs

# MLflow dashboard
open http://localhost:5000
```

### Option 2: Local Development

#### Backend

```bash
cd backend

# Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your settings

# Start backend
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

#### Frontend

```bash
cd frontend
npm install
npm start
```

#### Qdrant (Production mode)

```bash
docker run -p 6333:6333 qdrant/qdrant
```

## Configuration

All settings are controlled via environment variables (see `backend/config.py`):

| Variable | Default | Description |
|---|---|---|
| `USE_FAISS` | `true` | Use FAISS (dev) or Qdrant (prod) |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant server URL |
| `QDRANT_API_KEY` | (none) | Qdrant cloud API key |
| `EMBEDDING_MODEL` | `sentence-transformers/all-mpnet-base-v2` | HuggingFace embedding model |
| `LLM_MODEL` | `mistralai/Mistral-7B-Instruct-v0.2` | LLM for analysis |
| `TOP_K` | `5` | Chunks to retrieve per query |
| `CONFIDENCE_THRESHOLD` | `0.7` | Min confidence score for issues |
| `GROUNDING_THRESHOLD` | `0.8` | Min fuzzy-match score for grounding |
| `MLFLOW_TRACKING_URI` | `http://localhost:5000` | MLflow server URI |
| `MAX_FILE_SIZE_MB` | `50` | Max upload size in MB |

Create a `.env` file in the `backend/` directory:

```env
USE_FAISS=true
EMBEDDING_MODEL=sentence-transformers/all-mpnet-base-v2
LLM_MODEL=mistralai/Mistral-7B-Instruct-v0.2
CONFIDENCE_THRESHOLD=0.7
MLFLOW_TRACKING_URI=http://localhost:5000
```

## API Endpoints

### POST /analyze
Upload a contract for analysis.

```bash
curl -X POST http://localhost:8000/analyze \
  -F "file=@contract.pdf"
```

Response:
```json
{
  "contract_id": "uuid",
  "filename": "contract.pdf",
  "total_issues": 5,
  "high_risk_count": 2,
  "overall_risk_score": 6.8,
  "issues": [
    {
      "clause_type": "LIABILITY",
      "risk_level": "CRITICAL",
      "clause_text": "...",
      "explanation": "...",
      "suggested_fix": "...",
      "confidence_score": 0.92,
      "grounded": true
    }
  ],
  "grounded": true,
  "processing_time": 8.3
}
```

### GET /health
```bash
curl http://localhost:8000/health
```

### GET /evaluation/run
Run RAGAS evaluation on sample data:
```bash
curl http://localhost:8000/evaluation/run
```

### GET /stats
Pipeline statistics:
```bash
curl http://localhost:8000/stats
```

## Fine-Tuning

The `finetuning.py` module provides a complete LoRA/QLoRA fine-tuning pipeline:

```bash
# Run the demo fine-tuning pipeline
cd backend
python finetuning.py
```

This will:
1. Generate 100 synthetic legal clause training samples
2. Load a base model with 4-bit QLoRA quantization
3. Apply LoRA adapters (r=16, alpha=32)
4. Train for 1 epoch (demo)
5. Evaluate perplexity and classification accuracy
6. Save LoRA adapters

To use a fine-tuned model:
```env
FINETUNED_MODEL_PATH=/path/to/adapter
USE_FINETUNED_MODEL=true
```

## LangGraph Workflow

The `orchestration.py` module implements a stateful graph:

```
parse_node
    ↓
chunk_and_embed_node
    ↓
retrieve_node  ←──────────────────────┐
    ↓                                  │
analyze_node                           │
    ↓                                  │
validate_node → (valid) → END          │
    ↓                                  │
    → (invalid, retry < 2) → retry_node ┘
    → (invalid, retry = 2) → END
```

## Evaluation

RAGAS metrics are computed on every analysis and logged to MLflow:

- **Faithfulness**: Are LLM claims grounded in retrieved context?
- **Answer Relevancy**: Does the analysis address the risk question?
- **Context Precision**: What fraction of retrieved chunks are relevant?
- **Context Recall**: Does the context cover the ground truth?

View results at `http://localhost:5000` (MLflow UI).

## Development Notes

- **FAISS mode** (`USE_FAISS=true`): Uses in-memory FAISS indices, no external DB required. Indices are per-request and cleared after analysis.
- **Qdrant mode** (`USE_FAISS=false`): Persistent vector storage, suitable for production multi-tenant deployments.
- **LLM fallback**: If the configured LLM cannot be loaded, the system falls back to a keyword-based rule analyzer that still produces structured output.
- **Guardrails**: Every LLM output passes through schema validation, fuzzy-match grounding checks (rapidfuzz), and confidence thresholds before being returned to the user.

## License

MIT License - see LICENSE file for details.

## Disclaimer

This tool provides AI-assisted analysis for informational purposes only. Always consult a qualified attorney for legal advice.
