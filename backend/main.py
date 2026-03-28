"""
FastAPI application for the Legal Contract Risk Analyzer.

Provides endpoints for:
- POST /analyze: Upload and analyze a contract (PDF/DOCX)
- GET /health: Health check with component status
- GET /evaluation/run: Run RAGAS evaluation on sample data
- POST /query: Query an analyzed contract with natural language
"""

import logging
import os
import time
import uuid
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from config import get_settings
from evaluation import RAGASEvaluator, create_sample_evaluation_data
from models import AnalysisResult, AnalysisRequest, EvaluationResult, HealthResponse
from orchestration import ContractOrchestrator
from rag_pipeline import LegalRAGPipeline
from utils import parse_document

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)

settings = get_settings()

# ---------------------------------------------------------------------------
# Global component instances (initialized at startup)
# ---------------------------------------------------------------------------

_rag_pipeline: Optional[LegalRAGPipeline] = None
_orchestrator: Optional[ContractOrchestrator] = None
_evaluator: Optional[RAGASEvaluator] = None
_startup_errors: list = []


# ---------------------------------------------------------------------------
# Application lifespan
# ---------------------------------------------------------------------------

@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Manage application startup and shutdown.

    On startup: initialize RAG pipeline, orchestrator, and evaluator.
    On shutdown: clean up resources.
    """
    global _rag_pipeline, _orchestrator, _evaluator, _startup_errors

    logger.info("Starting Legal Contract Risk Analyzer...")
    logger.info(f"Config: USE_FAISS={settings.USE_FAISS}, MODEL={settings.LLM_MODEL}")

    # Initialize RAG pipeline
    try:
        logger.info("Initializing RAG pipeline...")
        _rag_pipeline = LegalRAGPipeline(
            use_faiss=settings.USE_FAISS,
            embedding_model=settings.EMBEDDING_MODEL,
            qdrant_url=settings.QDRANT_URL,
            qdrant_api_key=settings.QDRANT_API_KEY,
            collection_name=settings.QDRANT_COLLECTION_NAME,
            chunk_size=settings.CHUNK_SIZE,
            chunk_overlap=settings.CHUNK_OVERLAP,
            embedding_dimension=settings.EMBEDDING_DIMENSION,
        )
        logger.info("RAG pipeline initialized")
    except Exception as e:
        logger.error(f"RAG pipeline initialization failed: {e}")
        _startup_errors.append(f"RAG pipeline: {str(e)}")

    # Initialize orchestrator
    try:
        logger.info("Initializing contract orchestrator...")
        _orchestrator = ContractOrchestrator(rag_pipeline=_rag_pipeline)
        logger.info("Contract orchestrator initialized")
    except Exception as e:
        logger.error(f"Orchestrator initialization failed: {e}")
        _startup_errors.append(f"Orchestrator: {str(e)}")

    # Initialize evaluator
    try:
        logger.info("Initializing RAGAS evaluator...")
        _evaluator = RAGASEvaluator(
            mlflow_tracking_uri=settings.MLFLOW_TRACKING_URI,
            experiment_name=settings.MLFLOW_EXPERIMENT_NAME,
        )
        logger.info("RAGAS evaluator initialized")
    except Exception as e:
        logger.warning(f"Evaluator initialization warning: {e}")
        _startup_errors.append(f"Evaluator: {str(e)}")

    if _startup_errors:
        logger.warning(f"Startup completed with {len(_startup_errors)} warnings: {_startup_errors}")
    else:
        logger.info("All components initialized successfully")

    yield

    # Shutdown
    logger.info("Shutting down Legal Contract Risk Analyzer...")
    _rag_pipeline = None
    _orchestrator = None
    _evaluator = None
    logger.info("Shutdown complete")


# ---------------------------------------------------------------------------
# FastAPI app
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Legal Contract Risk Analyzer",
    description=(
        "AI-powered legal contract risk analysis using RAG, LangGraph, "
        "and HuggingFace models. Upload PDF or DOCX contracts for instant "
        "risk identification with grounded explanations."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# ---------------------------------------------------------------------------
# CORS middleware
# ---------------------------------------------------------------------------

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS"],
    allow_headers=["*"],
)


# ---------------------------------------------------------------------------
# Helper utilities
# ---------------------------------------------------------------------------

def _get_orchestrator() -> ContractOrchestrator:
    """Get the orchestrator instance, raising HTTPException if unavailable."""
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Analysis service is not available. Check server logs for startup errors.",
        )
    return _orchestrator


def _validate_file(file: UploadFile) -> None:
    """
    Validate uploaded file type and size.

    Raises HTTPException if validation fails.
    """
    # Check filename
    if not file.filename:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="No filename provided",
        )

    # Check extension
    filename_lower = file.filename.lower()
    allowed = [".pdf", ".docx"]
    if not any(filename_lower.endswith(ext) for ext in allowed):
        extension = file.filename.rsplit(".", 1)[-1] if "." in file.filename else "unknown"
        raise HTTPException(
            status_code=status.HTTP_415_UNSUPPORTED_MEDIA_TYPE,
            detail=(
                f"Unsupported file type: .{extension}. "
                f"Allowed types: {', '.join(allowed)}"
            ),
        )

    # Check content type
    allowed_content_types = {
        "application/pdf",
        "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
        "application/msword",
        "application/octet-stream",  # Some clients send this for binary files
    }
    if file.content_type and file.content_type not in allowed_content_types:
        logger.warning(
            f"Unexpected content-type: {file.content_type} for file: {file.filename}"
        )
        # Don't block on content-type alone; rely on extension check


# ---------------------------------------------------------------------------
# Endpoints
# ---------------------------------------------------------------------------

@app.get(
    "/health",
    response_model=HealthResponse,
    summary="Health check",
    description="Check the status of all system components",
)
async def health_check() -> HealthResponse:
    """Return health status of all components."""
    components = {}

    # RAG pipeline
    if _rag_pipeline is not None:
        try:
            stats = _rag_pipeline.get_stats()
            components["rag_pipeline"] = f"healthy ({stats.get('store_type', 'unknown')})"
        except Exception as e:
            components["rag_pipeline"] = f"degraded: {str(e)}"
    else:
        components["rag_pipeline"] = "unavailable"

    # Orchestrator
    if _orchestrator is not None:
        components["orchestrator"] = "healthy"
    else:
        components["orchestrator"] = "unavailable"

    # Evaluator
    if _evaluator is not None:
        components["evaluator"] = "healthy"
    else:
        components["evaluator"] = "unavailable"

    # Vector store
    if _rag_pipeline is not None:
        store_type = "faiss" if settings.USE_FAISS else "qdrant"
        components["vector_store"] = f"healthy ({store_type})"
    else:
        components["vector_store"] = "unavailable"

    # Overall status
    critical_components = ["rag_pipeline", "orchestrator"]
    all_healthy = all(
        "healthy" in components.get(c, "") for c in critical_components
    )

    if _startup_errors:
        overall_status = "degraded"
        components["startup_warnings"] = f"{len(_startup_errors)} warning(s)"
    elif all_healthy:
        overall_status = "healthy"
    else:
        overall_status = "degraded"

    return HealthResponse(
        status=overall_status,
        version="1.0.0",
        components=components,
    )


@app.post(
    "/analyze",
    response_model=AnalysisResult,
    summary="Analyze a contract",
    description=(
        "Upload a PDF or DOCX contract file for AI-powered risk analysis. "
        "Returns identified risk issues with explanations and suggested fixes."
    ),
    status_code=status.HTTP_200_OK,
)
async def analyze_contract(
    file: UploadFile = File(
        ...,
        description="Contract file to analyze (PDF or DOCX, max 50MB)",
    ),
) -> AnalysisResult:
    """
    Analyze a contract document for legal risks.

    Process:
    1. Validate file type and size
    2. Parse document (PDF/DOCX)
    3. Run LangGraph orchestration workflow:
       - Chunk and embed document
       - Retrieve relevant passages
       - Analyze with LLM
       - Validate with guardrails
    4. Return structured risk analysis
    """
    orchestrator = _get_orchestrator()
    request_id = str(uuid.uuid4())[:8]

    logger.info(
        f"[{request_id}] Analysis request: filename={file.filename}, "
        f"content_type={file.content_type}"
    )

    # Validate file
    _validate_file(file)

    # Read file content
    start_time = time.time()
    try:
        file_bytes = await file.read()
    except Exception as e:
        logger.error(f"[{request_id}] File read error: {e}")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail=f"Failed to read uploaded file: {str(e)}",
        )

    # Check file size
    file_size_mb = len(file_bytes) / (1024 * 1024)
    if file_size_mb > settings.MAX_FILE_SIZE_MB:
        raise HTTPException(
            status_code=status.HTTP_413_REQUEST_ENTITY_TOO_LARGE,
            detail=(
                f"File size ({file_size_mb:.1f}MB) exceeds maximum "
                f"allowed size ({settings.MAX_FILE_SIZE_MB}MB)"
            ),
        )

    if len(file_bytes) == 0:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Uploaded file is empty",
        )

    logger.info(
        f"[{request_id}] File read: {file_size_mb:.2f}MB, "
        f"filename={file.filename}"
    )

    # Parse document
    try:
        document_text = parse_document(file.filename, file_bytes)
    except ValueError as e:
        logger.error(f"[{request_id}] Document parsing error: {e}")
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=f"Document parsing failed: {str(e)}",
        )
    except Exception as e:
        logger.error(f"[{request_id}] Unexpected parsing error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Internal error during document parsing",
        )

    if not document_text or len(document_text.strip()) < 50:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail=(
                "Document appears to be empty or contains no extractable text. "
                "If this is a scanned PDF, please use an OCR tool first."
            ),
        )

    logger.info(
        f"[{request_id}] Document parsed: {len(document_text)} characters"
    )

    # Run analysis
    doc_id = str(uuid.uuid4())
    try:
        result = orchestrator.analyze_contract(
            text=document_text,
            doc_id=doc_id,
            filename=file.filename,
        )
    except Exception as e:
        logger.error(f"[{request_id}] Analysis error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Contract analysis failed: {str(e)}",
        )

    elapsed = time.time() - start_time
    logger.info(
        f"[{request_id}] Analysis complete: "
        f"issues={result.total_issues}, "
        f"risk_score={result.overall_risk_score}, "
        f"time={elapsed:.2f}s"
    )

    return result


@app.post(
    "/query",
    summary="Query an analyzed contract",
    description="Ask a natural language question about a specific contract",
)
async def query_contract(request: AnalysisRequest) -> dict:
    """
    Query retrieved contract chunks with a natural language question.
    Returns relevant passages from previously analyzed contracts.
    """
    if _rag_pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="RAG pipeline not available",
        )

    try:
        results = _rag_pipeline.retrieve(
            query=request.query,
            top_k=request.top_k,
            doc_id=request.contract_id,
        )
        return {
            "query": request.query,
            "results": results,
            "count": len(results),
        }
    except Exception as e:
        logger.error(f"Query error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Query failed: {str(e)}",
        )


@app.get(
    "/evaluation/run",
    response_model=EvaluationResult,
    summary="Run RAGAS evaluation",
    description=(
        "Run RAGAS evaluation on sample contract analysis data. "
        "Computes faithfulness, context precision, context recall, "
        "and answer relevancy metrics."
    ),
)
async def run_evaluation() -> EvaluationResult:
    """
    Run RAGAS evaluation on sample data and log results to MLflow.

    Uses built-in sample evaluation data representing typical contract
    analysis Q&A pairs.
    """
    if _evaluator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Evaluation service not available",
        )

    logger.info("Starting RAGAS evaluation run")

    try:
        # Use sample evaluation data
        sample_data = create_sample_evaluation_data()

        metrics = _evaluator.evaluate(
            questions=sample_data["questions"],
            answers=sample_data["answers"],
            contexts=sample_data["contexts"],
            ground_truths=sample_data["ground_truths"],
        )

        run_id = _evaluator.log_experiment(
            metrics=metrics,
            params={
                "eval_type": "sample",
                "num_samples": len(sample_data["questions"]),
                "embedding_model": settings.EMBEDDING_MODEL,
                "llm_model": settings.LLM_MODEL,
                "use_faiss": settings.USE_FAISS,
            },
            run_name="api-triggered-eval",
        )

        overall = sum(metrics.values()) / len(metrics) if metrics else 0.0

        return EvaluationResult(
            faithfulness=metrics.get("faithfulness", 0.0),
            answer_relevancy=metrics.get("answer_relevancy", 0.0),
            context_precision=metrics.get("context_precision", 0.0),
            context_recall=metrics.get("context_recall", 0.0),
            overall_score=metrics.get("overall_score", overall),
            run_id=run_id,
            experiment_name=settings.MLFLOW_EXPERIMENT_NAME,
        )

    except Exception as e:
        logger.error(f"Evaluation error: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Evaluation failed: {str(e)}",
        )


@app.get(
    "/stats",
    summary="Get pipeline statistics",
    description="Return statistics about the vector store and indexed documents",
)
async def get_stats() -> dict:
    """Return RAG pipeline and vector store statistics."""
    if _orchestrator is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Orchestrator not available",
        )

    try:
        stats = _orchestrator.get_pipeline_stats()
        return {
            "pipeline_stats": stats,
            "config": {
                "embedding_model": settings.EMBEDDING_MODEL,
                "llm_model": settings.LLM_MODEL,
                "use_faiss": settings.USE_FAISS,
                "top_k": settings.TOP_K,
                "confidence_threshold": settings.CONFIDENCE_THRESHOLD,
            },
        }
    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Stats retrieval failed: {str(e)}",
        )


# ---------------------------------------------------------------------------
# Error handlers
# ---------------------------------------------------------------------------

@app.exception_handler(404)
async def not_found_handler(request, exc):
    return JSONResponse(
        status_code=404,
        content={"detail": f"Endpoint not found: {request.url.path}"},
    )


@app.exception_handler(500)
async def internal_error_handler(request, exc):
    logger.error(f"Unhandled internal error: {exc}", exc_info=True)
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error. Please check server logs."},
    )


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        "main:app",
        host=settings.API_HOST,
        port=settings.API_PORT,
        reload=False,
        log_level=settings.LOG_LEVEL.lower(),
        workers=1,
    )
