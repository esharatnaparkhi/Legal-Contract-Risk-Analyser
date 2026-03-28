"""
LangGraph workflow orchestration for the Legal Contract Risk Analyzer.

This module defines a stateful multi-node graph that orchestrates the full
contract analysis pipeline:
  parse → chunk_and_embed → retrieve → analyze → validate
  with conditional retry logic for low-confidence results.
"""

import json
import logging
import re
import time
import uuid
from typing import Any, Dict, List, Optional, Literal

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Attempt to import LangGraph; provide a clear error if missing.
# ---------------------------------------------------------------------------
try:
    from langgraph.graph import StateGraph, END
    LANGGRAPH_AVAILABLE = True
except ImportError:
    LANGGRAPH_AVAILABLE = False
    logger.warning(
        "langgraph not installed. ContractOrchestrator will use a linear fallback."
    )

from typing_extensions import TypedDict

from models import (
    AnalysisResult,
    ClauseType,
    CLAUSE_QUERIES,
    RiskIssue,
    RiskLevel,
    WorkflowState,
)
from rag_pipeline import LegalRAGPipeline
from guardrails import GuardrailsValidator
from config import get_settings

settings = get_settings()

# ---------------------------------------------------------------------------
# Graph state
# ---------------------------------------------------------------------------

class GraphState(TypedDict):
    """Full state dictionary passed between LangGraph nodes."""
    # Input
    document_text: str
    doc_id: str
    filename: str

    # Processing
    chunks: List[str]
    retrieved_chunks: List[Dict[str, Any]]

    # LLM output
    raw_llm_output: str
    analysis_result: Optional[Dict[str, Any]]

    # Validation
    validation_passed: bool
    grounded: bool
    warnings: List[str]
    errors: List[str]

    # Control flow
    retry_count: int
    confidence_threshold: float
    max_retries: int

    # Metadata
    processing_start_time: float
    chunks_indexed: int


# ---------------------------------------------------------------------------
# Node implementations
# ---------------------------------------------------------------------------

def parse_node(state: GraphState) -> GraphState:
    """
    Validate that document_text is present and non-empty.
    In practice the text is already parsed before the graph runs,
    so this node serves as a guard and metadata initializer.
    """
    logger.info(f"[parse_node] doc_id={state['doc_id']}")

    errors = list(state.get("errors", []))
    text = state.get("document_text", "")

    if not text or not text.strip():
        errors.append("document_text is empty or missing")
        return {**state, "errors": errors}

    if len(text) < 50:
        errors.append(f"document_text is suspiciously short ({len(text)} chars)")

    logger.info(f"[parse_node] Document validated: {len(text)} characters")
    return {**state, "errors": errors}


def chunk_and_embed_node(state: GraphState, rag_pipeline: LegalRAGPipeline) -> GraphState:
    """
    Chunk the document text and index it in the vector store.
    """
    logger.info(f"[chunk_and_embed_node] doc_id={state['doc_id']}")

    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))

    if errors:
        # Skip if previous nodes already failed
        return state

    try:
        doc_id = state["doc_id"]
        text = state["document_text"]
        filename = state.get("filename", "unknown")

        metadata = {
            "filename": filename,
            "doc_id": doc_id,
            "ingested_at": time.time(),
        }

        chunks_indexed = rag_pipeline.ingest_document(
            text=text,
            doc_id=doc_id,
            metadata=metadata,
        )

        logger.info(f"[chunk_and_embed_node] Indexed {chunks_indexed} chunks")
        return {**state, "chunks_indexed": chunks_indexed, "errors": errors, "warnings": warnings}

    except Exception as e:
        logger.error(f"[chunk_and_embed_node] Error: {e}", exc_info=True)
        errors.append(f"Embedding/indexing failed: {str(e)}")
        return {**state, "errors": errors, "chunks_indexed": 0}


def retrieve_node(state: GraphState, rag_pipeline: LegalRAGPipeline) -> GraphState:
    """
    Retrieve relevant chunks for each clause type query.
    Builds a consolidated list of unique retrieved passages.
    """
    logger.info(f"[retrieve_node] doc_id={state['doc_id']}")

    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))

    if errors:
        return state

    doc_id = state["doc_id"]
    top_k = settings.TOP_K

    # Collect all queries across clause types
    all_queries: List[str] = []
    for clause_type, queries in CLAUSE_QUERIES.items():
        all_queries.extend(queries)

    # Also add generic contract risk queries
    all_queries.extend([
        "unfair one-sided clause obligation",
        "penalty fee automatic renewal",
        "unlimited damages liability waiver",
        "exclusivity restriction obligation",
    ])

    try:
        retrieved = rag_pipeline.retrieve_multi_query(
            queries=all_queries[:12],  # Cap to avoid excessive calls
            top_k=top_k,
            doc_id=doc_id,
        )

        retrieved_chunks = [r["text"] for r in retrieved if r.get("text")]

        if not retrieved_chunks:
            warnings.append("No relevant chunks retrieved – analysis may be less accurate")

        logger.info(f"[retrieve_node] Retrieved {len(retrieved_chunks)} unique chunks")
        return {**state, "retrieved_chunks": retrieved_chunks, "warnings": warnings, "errors": errors}

    except Exception as e:
        logger.error(f"[retrieve_node] Error: {e}", exc_info=True)
        errors.append(f"Retrieval failed: {str(e)}")
        return {**state, "retrieved_chunks": [], "errors": errors}


def analyze_node(state: GraphState) -> GraphState:
    """
    Call the LLM with retrieved context to identify risk issues.

    Uses a structured JSON prompt to obtain RiskIssue-shaped output.
    Falls back to a rule-based analyzer if the LLM is unavailable.
    """
    logger.info(f"[analyze_node] doc_id={state['doc_id']}")

    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))

    if errors:
        return state

    retrieved_chunks = state.get("retrieved_chunks", [])
    context = "\n\n---\n\n".join(retrieved_chunks[:8]) if retrieved_chunks else state.get("document_text", "")[:3000]

    # Build the LLM prompt
    system_prompt = _build_system_prompt()
    user_prompt = _build_user_prompt(context, state["filename"])

    raw_output = ""
    analysis_result = None

    # Try HuggingFace LLM first
    try:
        raw_output = _call_llm(system_prompt, user_prompt)
        analysis_result = _parse_llm_json(raw_output)
        logger.info(f"[analyze_node] LLM analysis returned {len(analysis_result.get('issues', []))} issues")
    except Exception as e:
        logger.warning(f"[analyze_node] LLM call failed ({e}); using rule-based fallback")
        warnings.append(f"LLM unavailable ({type(e).__name__}); using keyword-based analysis")
        analysis_result = _rule_based_analyzer(context, state["filename"])
        raw_output = json.dumps(analysis_result)

    return {
        **state,
        "raw_llm_output": raw_output,
        "analysis_result": analysis_result,
        "errors": errors,
        "warnings": warnings,
    }


def validate_node(
    state: GraphState,
    validator: GuardrailsValidator,
) -> GraphState:
    """
    Run guardrails validation on the analysis result.
    Marks the state as valid or triggers retry logic.
    """
    logger.info(f"[validate_node] doc_id={state['doc_id']}")

    errors = list(state.get("errors", []))
    warnings = list(state.get("warnings", []))

    analysis_result = state.get("analysis_result")
    retrieved_chunks = state.get("retrieved_chunks", [])
    threshold = state.get("confidence_threshold", settings.CONFIDENCE_THRESHOLD)

    if not analysis_result:
        errors.append("No analysis result to validate")
        return {**state, "validation_passed": False, "errors": errors}

    try:
        validated_output, new_warnings = validator.validate_output(
            analysis_output=analysis_result,
            retrieved_chunks=retrieved_chunks,
            threshold=threshold,
        )
        warnings.extend(new_warnings)

        issues = validated_output.get("issues", [])
        grounded = validated_output.get("grounded", False)

        # Check overall validation status
        has_issues = len(issues) > 0
        min_confidence_met = all(
            float(i.get("confidence_score", 0)) >= threshold
            for i in issues
        )

        validation_passed = has_issues and min_confidence_met

        # Even if no issues found, that is still valid (clean contract)
        if not has_issues:
            validation_passed = True
            warnings.append(
                "No risk issues identified above confidence threshold – "
                "contract appears low risk or model confidence was insufficient"
            )

        logger.info(
            f"[validate_node] validation_passed={validation_passed}, "
            f"issues={len(issues)}, grounded={grounded}"
        )

        return {
            **state,
            "analysis_result": {**analysis_result, "issues": issues},
            "validation_passed": validation_passed,
            "grounded": grounded,
            "warnings": warnings,
            "errors": errors,
        }

    except Exception as e:
        logger.error(f"[validate_node] Error: {e}", exc_info=True)
        errors.append(f"Validation failed: {str(e)}")
        return {**state, "validation_passed": False, "errors": errors}


def retry_node(state: GraphState) -> GraphState:
    """
    Increment the retry counter and lower the confidence threshold slightly
    to allow more issues through on the next attempt.
    """
    retry_count = state.get("retry_count", 0) + 1
    new_threshold = max(0.4, state.get("confidence_threshold", 0.7) - 0.1)

    logger.info(
        f"[retry_node] retry={retry_count}, "
        f"new_confidence_threshold={new_threshold:.2f}"
    )

    warnings = list(state.get("warnings", []))
    warnings.append(
        f"Retry {retry_count}: lowering confidence threshold to {new_threshold:.2f}"
    )

    return {
        **state,
        "retry_count": retry_count,
        "confidence_threshold": new_threshold,
        "warnings": warnings,
        # Clear previous analysis to re-run
        "analysis_result": None,
        "raw_llm_output": "",
        "retrieved_chunks": [],
    }


# ---------------------------------------------------------------------------
# Routing function
# ---------------------------------------------------------------------------

def should_retry(state: GraphState) -> Literal["retry", "end"]:
    """
    Decide whether to retry or end the workflow.

    Retry conditions:
    - Validation did not pass
    - Retry count has not exceeded max_retries
    - There are no hard errors (only soft validation failures)
    """
    if state.get("errors"):
        logger.info("[router] Hard errors present – ending workflow")
        return "end"

    if state.get("validation_passed", False):
        return "end"

    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", settings.MAX_RETRIES)

    if retry_count < max_retries:
        logger.info(f"[router] Validation failed, retrying ({retry_count + 1}/{max_retries})")
        return "retry"

    logger.info("[router] Max retries reached – ending workflow")
    return "end"


# ---------------------------------------------------------------------------
# LLM helpers
# ---------------------------------------------------------------------------

def _build_system_prompt() -> str:
    return """You are a senior legal analyst specializing in contract risk assessment.
Your task is to analyze legal contract text and identify risk issues.

For each risk issue found, output a JSON object with this exact structure:
{
  "issues": [
    {
      "clause_type": "<one of: LIABILITY, INDEMNIFICATION, TERMINATION, CONFIDENTIALITY, PAYMENT, INTELLECTUAL_PROPERTY, DISPUTE_RESOLUTION, GOVERNING_LAW, FORCE_MAJEURE, NON_COMPETE, OTHER>",
      "clause_text": "<exact text of the problematic clause>",
      "risk_level": "<one of: LOW, MEDIUM, HIGH, CRITICAL>",
      "explanation": "<detailed explanation of why this is risky>",
      "suggested_fix": "<specific suggested modification to reduce risk>",
      "confidence_score": <float between 0.0 and 1.0>,
      "page_number": <integer or null>,
      "section": "<section name or null>"
    }
  ]
}

Rules:
- Only include clauses that actually appear in the provided text
- Set confidence_score based on how certain you are about the risk
- CRITICAL: clauses that expose party to unlimited liability, immediate termination without cause
- HIGH: unfair indemnification, very broad confidentiality, payment penalties
- MEDIUM: ambiguous terms, one-sided obligations
- LOW: minor stylistic issues
- Return ONLY valid JSON, no markdown or explanation outside the JSON"""


def _build_user_prompt(context: str, filename: str) -> str:
    return f"""Analyze the following contract excerpts from "{filename}" for legal risks.

CONTRACT TEXT:
{context}

Identify all risk issues and return as JSON:"""


def _call_llm(system_prompt: str, user_prompt: str) -> str:
    """
    Call the configured LLM model for analysis.

    Tries (in order):
    1. Local HuggingFace pipeline
    2. Simple transformers generation
    """
    model_name = settings.LLM_MODEL

    try:
        from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM
        import torch

        logger.info(f"Loading LLM: {model_name}")

        # Use text-generation pipeline
        tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)

        # Determine device
        device = "cuda" if torch.cuda.is_available() else "cpu"
        logger.info(f"Using device: {device}")

        # For instruction-following models, format as chat
        if hasattr(tokenizer, "apply_chat_template"):
            messages = [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ]
            formatted_prompt = tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
            )
        else:
            formatted_prompt = f"{system_prompt}\n\nUser: {user_prompt}\n\nAssistant:"

        generator = pipeline(
            "text-generation",
            model=model_name,
            tokenizer=tokenizer,
            max_new_tokens=settings.LLM_MAX_TOKENS,
            temperature=settings.LLM_TEMPERATURE,
            do_sample=settings.LLM_TEMPERATURE > 0,
            device=device,
            trust_remote_code=True,
        )

        result = generator(formatted_prompt)
        generated_text = result[0]["generated_text"]

        # Extract only the new tokens (after the prompt)
        if formatted_prompt in generated_text:
            generated_text = generated_text[len(formatted_prompt):]

        return generated_text.strip()

    except Exception as e:
        logger.error(f"LLM call failed: {e}")
        raise


def _parse_llm_json(raw_output: str) -> Dict[str, Any]:
    """
    Parse JSON from LLM raw output.

    Handles:
    - Clean JSON
    - JSON wrapped in markdown code blocks
    - JSON embedded in prose text
    """
    text = raw_output.strip()

    # Try direct parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass

    # Extract from markdown code block
    code_block = re.search(r"```(?:json)?\s*([\s\S]+?)\s*```", text)
    if code_block:
        try:
            return json.loads(code_block.group(1))
        except json.JSONDecodeError:
            pass

    # Find the first { ... } block
    brace_match = re.search(r"\{[\s\S]*\}", text)
    if brace_match:
        try:
            return json.loads(brace_match.group(0))
        except json.JSONDecodeError:
            pass

    # Last resort: try to salvage partial JSON
    logger.warning("Could not parse LLM JSON output; returning empty issues list")
    return {"issues": []}


# ---------------------------------------------------------------------------
# Rule-based fallback analyzer
# ---------------------------------------------------------------------------

def _rule_based_analyzer(text: str, filename: str) -> Dict[str, Any]:
    """
    Keyword-based risk analysis fallback when LLM is unavailable.

    Scans for known risky legal patterns and generates structured issues.
    """
    issues = []
    text_lower = text.lower()

    risk_patterns = [
        {
            "patterns": ["unlimited liability", "no cap on damages", "without limitation"],
            "clause_type": "LIABILITY",
            "risk_level": "CRITICAL",
            "explanation": (
                "The contract contains unlimited liability language, exposing you to "
                "potentially catastrophic financial risk with no ceiling."
            ),
            "suggested_fix": (
                "Add a liability cap clause limiting exposure to a fixed amount "
                "(e.g., the total fees paid in the preceding 12 months)."
            ),
            "confidence": 0.85,
        },
        {
            "patterns": ["indemnify and hold harmless", "defend, indemnify"],
            "clause_type": "INDEMNIFICATION",
            "risk_level": "HIGH",
            "explanation": (
                "Broad indemnification clause requiring defense against third-party claims "
                "with potentially no reciprocal obligation from the other party."
            ),
            "suggested_fix": (
                "Narrow the indemnification scope to gross negligence and willful misconduct, "
                "and require mutual indemnification."
            ),
            "confidence": 0.80,
        },
        {
            "patterns": ["terminate for convenience", "terminate without cause", "terminate at any time"],
            "clause_type": "TERMINATION",
            "risk_level": "HIGH",
            "explanation": (
                "The other party can terminate the agreement without cause or notice, "
                "leaving you without recourse or compensation."
            ),
            "suggested_fix": (
                "Require a minimum notice period (e.g., 30 days) and compensation "
                "for work in progress upon termination for convenience."
            ),
            "confidence": 0.82,
        },
        {
            "patterns": ["perpetual confidentiality", "confidentiality shall survive indefinitely"],
            "clause_type": "CONFIDENTIALITY",
            "risk_level": "MEDIUM",
            "explanation": (
                "Perpetual confidentiality obligations can create indefinite liability "
                "for information disclosure long after the contract ends."
            ),
            "suggested_fix": (
                "Limit confidentiality obligations to a reasonable period (2-5 years) "
                "after contract termination, with exceptions for publicly available information."
            ),
            "confidence": 0.75,
        },
        {
            "patterns": ["automatic renewal", "auto-renew", "automatically renewed"],
            "clause_type": "PAYMENT",
            "risk_level": "MEDIUM",
            "explanation": (
                "Automatic renewal clause may lock you into another term unexpectedly "
                "if cancellation notice is not provided within a narrow window."
            ),
            "suggested_fix": (
                "Negotiate a longer cancellation notice window (at least 60 days) "
                "and ensure clear notification requirements."
            ),
            "confidence": 0.78,
        },
        {
            "patterns": ["assigns all intellectual property", "work for hire", "all ip is owned"],
            "clause_type": "INTELLECTUAL_PROPERTY",
            "risk_level": "HIGH",
            "explanation": (
                "Broad IP assignment clause may transfer ownership of all work product, "
                "including pre-existing IP and independently developed work."
            ),
            "suggested_fix": (
                "Carve out pre-existing IP and independently developed materials. "
                "Limit assignment to deliverables specifically created under this contract."
            ),
            "confidence": 0.80,
        },
        {
            "patterns": ["mandatory arbitration", "waiver of jury trial", "no class action"],
            "clause_type": "DISPUTE_RESOLUTION",
            "risk_level": "MEDIUM",
            "explanation": (
                "Mandatory arbitration and jury trial waiver may limit your legal remedies "
                "and increase dispute resolution costs."
            ),
            "suggested_fix": (
                "Negotiate to allow court proceedings for injunctive relief, "
                "and ensure arbitration rules and costs are clearly specified."
            ),
            "confidence": 0.72,
        },
        {
            "patterns": ["non-compete", "not compete", "competing business"],
            "clause_type": "NON_COMPETE",
            "risk_level": "HIGH",
            "explanation": (
                "Non-compete restriction may significantly limit future business opportunities "
                "in your industry without adequate compensation."
            ),
            "suggested_fix": (
                "Narrow the geographic scope, shorten the duration (max 12 months), "
                "and define the restricted activities precisely."
            ),
            "confidence": 0.77,
        },
        {
            "patterns": ["late payment penalty", "interest rate", "overdue charges"],
            "clause_type": "PAYMENT",
            "risk_level": "LOW",
            "explanation": (
                "Late payment penalties and interest charges may accumulate quickly "
                "if payment terms are unclear or disputed."
            ),
            "suggested_fix": (
                "Ensure payment due dates are clearly defined, "
                "and that interest rates comply with applicable usury laws."
            ),
            "confidence": 0.70,
        },
    ]

    for pattern_def in risk_patterns:
        for pattern in pattern_def["patterns"]:
            if pattern in text_lower:
                # Find the surrounding sentence for clause_text
                idx = text_lower.find(pattern)
                snippet_start = max(0, text_lower.rfind(".", 0, idx) + 1)
                snippet_end = min(len(text), text_lower.find(".", idx) + 1)
                clause_text = text[snippet_start:snippet_end].strip()

                if not clause_text:
                    clause_text = text[max(0, idx - 50):min(len(text), idx + len(pattern) + 100)].strip()

                issues.append({
                    "clause_type": pattern_def["clause_type"],
                    "clause_text": clause_text[:500],
                    "risk_level": pattern_def["risk_level"],
                    "explanation": pattern_def["explanation"],
                    "suggested_fix": pattern_def["suggested_fix"],
                    "confidence_score": pattern_def["confidence"],
                    "page_number": None,
                    "section": None,
                })
                break  # Only add one issue per pattern group

    return {"issues": issues}


# ---------------------------------------------------------------------------
# Main orchestrator class
# ---------------------------------------------------------------------------

class ContractOrchestrator:
    """
    Orchestrates the full contract analysis workflow using LangGraph.

    The graph flows through:
      parse → chunk_and_embed → retrieve → analyze → validate
    with conditional edges from validate back to retrieve (via retry_node)
    when confidence is insufficient, up to MAX_RETRIES times.
    """

    def __init__(
        self,
        rag_pipeline: Optional[LegalRAGPipeline] = None,
        validator: Optional[GuardrailsValidator] = None,
    ):
        """
        Initialize the orchestrator.

        Args:
            rag_pipeline: Pre-configured RAG pipeline instance
            validator: Pre-configured guardrails validator instance
        """
        self.settings = get_settings()

        # Initialize dependencies
        self.rag_pipeline = rag_pipeline or LegalRAGPipeline(
            use_faiss=self.settings.USE_FAISS,
            embedding_model=self.settings.EMBEDDING_MODEL,
            qdrant_url=self.settings.QDRANT_URL,
            qdrant_api_key=self.settings.QDRANT_API_KEY,
            collection_name=self.settings.QDRANT_COLLECTION_NAME,
            chunk_size=self.settings.CHUNK_SIZE,
            chunk_overlap=self.settings.CHUNK_OVERLAP,
            embedding_dimension=self.settings.EMBEDDING_DIMENSION,
        )

        self.validator = validator or GuardrailsValidator(
            grounding_threshold=self.settings.GROUNDING_THRESHOLD,
            confidence_threshold=self.settings.CONFIDENCE_THRESHOLD,
        )

        # Build and compile the graph
        if LANGGRAPH_AVAILABLE:
            self._graph = self._build_graph()
            logger.info("ContractOrchestrator initialized with LangGraph")
        else:
            self._graph = None
            logger.info("ContractOrchestrator initialized with linear fallback")

    def _build_graph(self):
        """Construct and compile the LangGraph StateGraph."""
        workflow = StateGraph(GraphState)

        # ----------------------------------------------------------------
        # Bind node functions to dependencies via closures
        # ----------------------------------------------------------------

        rag = self.rag_pipeline
        val = self.validator

        def _parse(state: GraphState) -> GraphState:
            return parse_node(state)

        def _chunk_embed(state: GraphState) -> GraphState:
            return chunk_and_embed_node(state, rag)

        def _retrieve(state: GraphState) -> GraphState:
            return retrieve_node(state, rag)

        def _analyze(state: GraphState) -> GraphState:
            return analyze_node(state)

        def _validate(state: GraphState) -> GraphState:
            return validate_node(state, val)

        def _retry(state: GraphState) -> GraphState:
            return retry_node(state)

        # ----------------------------------------------------------------
        # Register nodes
        # ----------------------------------------------------------------
        workflow.add_node("parse", _parse)
        workflow.add_node("chunk_and_embed", _chunk_embed)
        workflow.add_node("retrieve", _retrieve)
        workflow.add_node("analyze", _analyze)
        workflow.add_node("validate", _validate)
        workflow.add_node("retry", _retry)

        # ----------------------------------------------------------------
        # Set entry point
        # ----------------------------------------------------------------
        workflow.set_entry_point("parse")

        # ----------------------------------------------------------------
        # Linear edges
        # ----------------------------------------------------------------
        workflow.add_edge("parse", "chunk_and_embed")
        workflow.add_edge("chunk_and_embed", "retrieve")
        workflow.add_edge("retrieve", "analyze")
        workflow.add_edge("analyze", "validate")

        # ----------------------------------------------------------------
        # Conditional edge from validate
        # ----------------------------------------------------------------
        workflow.add_conditional_edges(
            "validate",
            should_retry,
            {
                "retry": "retry",
                "end": END,
            },
        )

        # ----------------------------------------------------------------
        # Retry loops back to retrieve (re-retrieval with lower threshold)
        # ----------------------------------------------------------------
        workflow.add_edge("retry", "retrieve")

        return workflow.compile()

    def _build_initial_state(
        self,
        text: str,
        doc_id: str,
        filename: str,
    ) -> GraphState:
        """Build the initial workflow state dictionary."""
        return GraphState(
            document_text=text,
            doc_id=doc_id,
            filename=filename,
            chunks=[],
            retrieved_chunks=[],
            raw_llm_output="",
            analysis_result=None,
            validation_passed=False,
            grounded=False,
            warnings=[],
            errors=[],
            retry_count=0,
            confidence_threshold=self.settings.CONFIDENCE_THRESHOLD,
            max_retries=self.settings.MAX_RETRIES,
            processing_start_time=time.time(),
            chunks_indexed=0,
        )

    def _state_to_result(
        self,
        state: GraphState,
        doc_id: str,
        filename: str,
    ) -> AnalysisResult:
        """Convert final workflow state to an AnalysisResult."""
        elapsed = time.time() - state.get("processing_start_time", time.time())

        raw_issues = state.get("analysis_result", {})
        if raw_issues:
            raw_issues = raw_issues.get("issues", [])
        else:
            raw_issues = []

        # Convert raw dicts to RiskIssue objects
        risk_issues: List[RiskIssue] = []
        for raw in raw_issues:
            try:
                # Normalize enum values before constructing
                clause_type_val = raw.get("clause_type", "OTHER")
                risk_level_val = raw.get("risk_level", "LOW")

                issue = RiskIssue(
                    clause_type=ClauseType(clause_type_val) if clause_type_val in [c.value for c in ClauseType] else ClauseType.OTHER,
                    clause_text=str(raw.get("clause_text", ""))[:2000],
                    risk_level=RiskLevel(risk_level_val) if risk_level_val in [r.value for r in RiskLevel] else RiskLevel.LOW,
                    explanation=str(raw.get("explanation", "")),
                    suggested_fix=str(raw.get("suggested_fix", "")),
                    confidence_score=float(raw.get("confidence_score", 0.5)),
                    page_number=raw.get("page_number"),
                    section=raw.get("section"),
                    grounded=bool(raw.get("grounded", True)),
                )
                risk_issues.append(issue)
            except Exception as e:
                logger.warning(f"Could not construct RiskIssue from {raw}: {e}")

        # Compute summary stats
        high_risk_count = sum(
            1 for i in risk_issues
            if i.risk_level in (RiskLevel.HIGH, RiskLevel.CRITICAL)
        )
        critical_count = sum(
            1 for i in risk_issues
            if i.risk_level == RiskLevel.CRITICAL
        )

        result = AnalysisResult(
            contract_id=doc_id,
            filename=filename,
            total_issues=len(risk_issues),
            high_risk_count=high_risk_count,
            critical_count=critical_count,
            issues=risk_issues,
            overall_risk_score=0.0,
            processing_time=round(elapsed, 3),
            grounded=state.get("grounded", False),
            warnings=state.get("warnings", []),
            document_length=len(state.get("document_text", "")),
            chunks_indexed=state.get("chunks_indexed", 0),
        )

        # Compute risk score after construction
        result.overall_risk_score = result.compute_risk_score()

        return result

    def analyze_contract(
        self,
        text: str,
        doc_id: Optional[str] = None,
        filename: str = "contract.pdf",
    ) -> AnalysisResult:
        """
        Run the full contract analysis workflow.

        Args:
            text: Document text content (pre-parsed)
            doc_id: Unique identifier (auto-generated if not provided)
            filename: Original filename for display

        Returns:
            AnalysisResult with all identified risk issues
        """
        if doc_id is None:
            doc_id = str(uuid.uuid4())

        logger.info(
            f"Starting contract analysis: doc_id={doc_id}, "
            f"filename={filename}, chars={len(text)}"
        )

        initial_state = self._build_initial_state(text, doc_id, filename)

        try:
            if self._graph is not None:
                # Run through LangGraph
                final_state = self._graph.invoke(initial_state)
            else:
                # Linear fallback
                final_state = self._run_linear(initial_state)

        except Exception as e:
            logger.error(f"Workflow error: {e}", exc_info=True)
            # Return a partial result with error information
            elapsed = time.time() - initial_state["processing_start_time"]
            return AnalysisResult(
                contract_id=doc_id,
                filename=filename,
                total_issues=0,
                high_risk_count=0,
                issues=[],
                overall_risk_score=0.0,
                processing_time=round(elapsed, 3),
                grounded=False,
                warnings=[f"Workflow error: {str(e)}"],
            )

        result = self._state_to_result(final_state, doc_id, filename)

        # Clean up index after analysis to free memory
        try:
            self.rag_pipeline.clear_index(doc_id)
        except Exception as e:
            logger.warning(f"Failed to clear index for {doc_id}: {e}")

        logger.info(
            f"Analysis complete: {result.total_issues} issues found, "
            f"risk_score={result.overall_risk_score}, time={result.processing_time}s"
        )

        return result

    def _run_linear(self, state: GraphState) -> GraphState:
        """
        Linear (non-LangGraph) execution of the workflow nodes.
        Used as fallback when langgraph is not installed.
        """
        logger.info("Running linear workflow fallback")

        rag = self.rag_pipeline
        val = self.validator

        state = parse_node(state)
        if state.get("errors"):
            return state

        state = chunk_and_embed_node(state, rag)
        if state.get("errors"):
            return state

        for attempt in range(state.get("max_retries", 2) + 1):
            state = retrieve_node(state, rag)
            state = analyze_node(state)
            state = validate_node(state, val)

            if state.get("validation_passed") or state.get("errors"):
                break

            if attempt < state.get("max_retries", 2):
                state = retry_node(state)

        return state

    def get_pipeline_stats(self) -> Dict[str, Any]:
        """Return statistics about the RAG pipeline."""
        return self.rag_pipeline.get_stats()
