"""
Pydantic models for the Legal Contract Risk Analyzer.
Defines all request/response schemas and workflow state types.
"""

from enum import Enum
from typing import Optional, List, Any, Dict
from pydantic import BaseModel, Field, field_validator
from typing_extensions import TypedDict
import uuid
from datetime import datetime


class RiskLevel(str, Enum):
    """Risk level classification for contract issues."""
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


class ClauseType(str, Enum):
    """Legal clause type classification."""
    LIABILITY = "LIABILITY"
    INDEMNIFICATION = "INDEMNIFICATION"
    TERMINATION = "TERMINATION"
    CONFIDENTIALITY = "CONFIDENTIALITY"
    PAYMENT = "PAYMENT"
    INTELLECTUAL_PROPERTY = "INTELLECTUAL_PROPERTY"
    DISPUTE_RESOLUTION = "DISPUTE_RESOLUTION"
    GOVERNING_LAW = "GOVERNING_LAW"
    FORCE_MAJEURE = "FORCE_MAJEURE"
    NON_COMPETE = "NON_COMPETE"
    OTHER = "OTHER"


class RiskIssue(BaseModel):
    """Represents a single identified risk issue in a contract."""
    issue_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this issue"
    )
    clause_type: ClauseType = Field(
        description="Type of legal clause"
    )
    clause_text: str = Field(
        description="The exact text of the problematic clause"
    )
    risk_level: RiskLevel = Field(
        description="Severity level of the risk"
    )
    explanation: str = Field(
        description="Detailed explanation of why this clause poses a risk"
    )
    suggested_fix: str = Field(
        description="Suggested modification to reduce the risk"
    )
    confidence_score: float = Field(
        ge=0.0,
        le=1.0,
        description="Model confidence score for this finding (0-1)"
    )
    page_number: Optional[int] = Field(
        default=None,
        description="Page number where the clause appears"
    )
    section: Optional[str] = Field(
        default=None,
        description="Section or heading where the clause appears"
    )
    grounded: bool = Field(
        default=True,
        description="Whether the clause text was found in retrieved context"
    )

    @field_validator("confidence_score")
    @classmethod
    def round_confidence(cls, v: float) -> float:
        return round(v, 4)

    model_config = {"use_enum_values": True}


class AnalysisResult(BaseModel):
    """Complete analysis result for a contract document."""
    contract_id: str = Field(
        default_factory=lambda: str(uuid.uuid4()),
        description="Unique identifier for this analysis run"
    )
    filename: str = Field(
        description="Original filename of the uploaded contract"
    )
    total_issues: int = Field(
        ge=0,
        description="Total number of identified risk issues"
    )
    high_risk_count: int = Field(
        ge=0,
        description="Number of HIGH or CRITICAL risk issues"
    )
    critical_count: int = Field(
        default=0,
        ge=0,
        description="Number of CRITICAL risk issues"
    )
    issues: List[RiskIssue] = Field(
        default_factory=list,
        description="List of all identified risk issues"
    )
    overall_risk_score: float = Field(
        ge=0.0,
        le=10.0,
        description="Overall risk score from 0 (safe) to 10 (critical)"
    )
    processing_time: float = Field(
        description="Time taken to analyze the contract in seconds"
    )
    grounded: bool = Field(
        description="Whether the analysis is grounded in retrieved context"
    )
    warnings: List[str] = Field(
        default_factory=list,
        description="Validation warnings from guardrails"
    )
    analyzed_at: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat(),
        description="ISO timestamp of when analysis was performed"
    )
    document_length: Optional[int] = Field(
        default=None,
        description="Character length of the analyzed document"
    )
    chunks_indexed: Optional[int] = Field(
        default=None,
        description="Number of chunks indexed in vector store"
    )

    @field_validator("overall_risk_score")
    @classmethod
    def round_risk_score(cls, v: float) -> float:
        return round(v, 2)

    def compute_risk_score(self) -> float:
        """Compute overall risk score from individual issues."""
        if not self.issues:
            return 0.0

        weight_map = {
            RiskLevel.LOW: 1.0,
            RiskLevel.MEDIUM: 3.0,
            RiskLevel.HIGH: 6.0,
            RiskLevel.CRITICAL: 10.0,
        }

        total_weight = sum(
            weight_map.get(issue.risk_level, 1.0) * issue.confidence_score
            for issue in self.issues
        )
        max_possible = len(self.issues) * 10.0
        score = (total_weight / max_possible) * 10.0 if max_possible > 0 else 0.0
        return round(min(score, 10.0), 2)


class AnalysisRequest(BaseModel):
    """Request model for querying analysis results."""
    query: str = Field(
        description="Natural language query about the contract"
    )
    top_k: int = Field(
        default=5,
        ge=1,
        le=20,
        description="Number of relevant chunks to retrieve"
    )
    contract_id: Optional[str] = Field(
        default=None,
        description="Specific contract ID to query (optional)"
    )


class HealthResponse(BaseModel):
    """Health check response."""
    status: str = Field(description="Service status")
    version: str = Field(default="1.0.0", description="API version")
    components: Dict[str, str] = Field(
        default_factory=dict,
        description="Status of individual components"
    )
    timestamp: str = Field(
        default_factory=lambda: datetime.utcnow().isoformat()
    )


class EvaluationResult(BaseModel):
    """RAGAS evaluation result."""
    faithfulness: float = Field(ge=0.0, le=1.0)
    answer_relevancy: float = Field(ge=0.0, le=1.0)
    context_precision: float = Field(ge=0.0, le=1.0)
    context_recall: float = Field(ge=0.0, le=1.0)
    overall_score: float = Field(ge=0.0, le=1.0)
    run_id: Optional[str] = Field(default=None)
    experiment_name: Optional[str] = Field(default=None)


# LangGraph workflow state
class WorkflowState(TypedDict):
    """State dictionary for the LangGraph contract analysis workflow."""
    # Input
    document_text: str
    doc_id: str
    filename: str

    # Processing stages
    chunks: List[str]
    embeddings: List[Any]
    retrieved_chunks: List[Dict[str, Any]]

    # Analysis output
    analysis_result: Optional[Dict[str, Any]]
    raw_llm_output: Optional[str]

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


# Clause type query templates for retrieval
CLAUSE_QUERIES = {
    ClauseType.LIABILITY: [
        "liability limitation cap damages",
        "consequential indirect damages waiver",
        "unlimited liability exposure"
    ],
    ClauseType.INDEMNIFICATION: [
        "indemnification indemnify hold harmless",
        "indemnification obligations third party claims",
        "broad indemnification without limitation"
    ],
    ClauseType.TERMINATION: [
        "termination for convenience without cause",
        "termination notice period requirements",
        "termination for breach cure period"
    ],
    ClauseType.CONFIDENTIALITY: [
        "confidentiality non-disclosure obligations",
        "confidential information definition scope",
        "perpetual confidentiality duration"
    ],
    ClauseType.PAYMENT: [
        "payment terms due date late fees",
        "payment penalties interest charges",
        "automatic renewal payment obligations"
    ],
    ClauseType.INTELLECTUAL_PROPERTY: [
        "intellectual property ownership assignment",
        "work for hire IP rights transfer",
        "license grant scope limitations"
    ],
    ClauseType.DISPUTE_RESOLUTION: [
        "dispute resolution arbitration clause",
        "mandatory arbitration waiver jury trial",
        "jurisdiction venue governing law"
    ],
    ClauseType.NON_COMPETE: [
        "non-compete non-solicitation restrictions",
        "geographic scope duration non-compete",
        "employee restriction post-termination"
    ],
}
