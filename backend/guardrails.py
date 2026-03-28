"""
Validation and grounding guardrails for the Legal Contract Risk Analyzer.
Ensures LLM outputs are well-formed, grounded in retrieved context, and meet
confidence thresholds before they are returned to the user.
"""

import logging
import re
from typing import Dict, List, Any, Tuple, Optional

logger = logging.getLogger(__name__)

# Valid values for enum fields
VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}
VALID_CLAUSE_TYPES = {
    "LIABILITY", "INDEMNIFICATION", "TERMINATION", "CONFIDENTIALITY",
    "PAYMENT", "INTELLECTUAL_PROPERTY", "DISPUTE_RESOLUTION",
    "GOVERNING_LAW", "FORCE_MAJEURE", "NON_COMPETE", "OTHER",
}

# Required fields for a RiskIssue
REQUIRED_ISSUE_FIELDS = {
    "clause_type",
    "clause_text",
    "risk_level",
    "explanation",
    "suggested_fix",
    "confidence_score",
}


class GuardrailsValidator:
    """
    Validates LLM analysis outputs against schema constraints, grounding
    requirements, and confidence thresholds.
    """

    def __init__(
        self,
        grounding_threshold: float = 0.8,
        confidence_threshold: float = 0.7,
    ):
        """
        Initialize the validator.

        Args:
            grounding_threshold: Minimum fuzzy match ratio for grounding checks (0-1)
            confidence_threshold: Minimum confidence score for an issue to be accepted
        """
        self.grounding_threshold = grounding_threshold
        self.confidence_threshold = confidence_threshold
        self._rapidfuzz_available = self._check_rapidfuzz()

    def _check_rapidfuzz(self) -> bool:
        """Check if rapidfuzz is available."""
        try:
            import rapidfuzz
            return True
        except ImportError:
            logger.warning(
                "rapidfuzz not available. "
                "Falling back to basic string matching for grounding checks."
            )
            return False

    def validate_json_schema(
        self,
        output: Dict[str, Any],
    ) -> Tuple[bool, List[str]]:
        """
        Validate the LLM output dictionary against the expected schema.

        Checks:
        - Required top-level keys are present
        - 'issues' is a list
        - Each issue has required fields with valid values
        - Numeric fields are within expected ranges

        Args:
            output: Parsed JSON output from LLM

        Returns:
            Tuple of (is_valid, list_of_error_messages)
        """
        errors = []

        if not isinstance(output, dict):
            return False, ["Output is not a dictionary"]

        # Check for 'issues' key
        if "issues" not in output:
            errors.append("Missing required field: 'issues'")
            return False, errors

        issues = output["issues"]
        if not isinstance(issues, list):
            errors.append(f"'issues' must be a list, got {type(issues).__name__}")
            return False, errors

        # Validate each issue
        for i, issue in enumerate(issues):
            issue_errors = self._validate_issue(issue, index=i)
            errors.extend(issue_errors)

        is_valid = len(errors) == 0
        if not is_valid:
            logger.warning(f"Schema validation failed with {len(errors)} errors")

        return is_valid, errors

    def _validate_issue(
        self,
        issue: Any,
        index: int,
    ) -> List[str]:
        """Validate a single issue dictionary."""
        errors = []
        prefix = f"Issue[{index}]"

        if not isinstance(issue, dict):
            return [f"{prefix}: not a dictionary (got {type(issue).__name__})"]

        # Check required fields
        for field in REQUIRED_ISSUE_FIELDS:
            if field not in issue:
                errors.append(f"{prefix}: missing required field '{field}'")

        # Validate clause_type
        clause_type = issue.get("clause_type")
        if clause_type is not None:
            if isinstance(clause_type, str):
                if clause_type.upper() not in VALID_CLAUSE_TYPES:
                    errors.append(
                        f"{prefix}: invalid clause_type '{clause_type}'. "
                        f"Must be one of: {sorted(VALID_CLAUSE_TYPES)}"
                    )
            else:
                errors.append(f"{prefix}: clause_type must be a string")

        # Validate risk_level
        risk_level = issue.get("risk_level")
        if risk_level is not None:
            if isinstance(risk_level, str):
                if risk_level.upper() not in VALID_RISK_LEVELS:
                    errors.append(
                        f"{prefix}: invalid risk_level '{risk_level}'. "
                        f"Must be one of: {sorted(VALID_RISK_LEVELS)}"
                    )
            else:
                errors.append(f"{prefix}: risk_level must be a string")

        # Validate clause_text
        clause_text = issue.get("clause_text")
        if clause_text is not None:
            if not isinstance(clause_text, str):
                errors.append(f"{prefix}: clause_text must be a string")
            elif len(clause_text.strip()) < 5:
                errors.append(f"{prefix}: clause_text is too short (minimum 5 characters)")

        # Validate explanation
        explanation = issue.get("explanation")
        if explanation is not None:
            if not isinstance(explanation, str):
                errors.append(f"{prefix}: explanation must be a string")
            elif len(explanation.strip()) < 10:
                errors.append(f"{prefix}: explanation is too short (minimum 10 characters)")

        # Validate suggested_fix
        suggested_fix = issue.get("suggested_fix")
        if suggested_fix is not None:
            if not isinstance(suggested_fix, str):
                errors.append(f"{prefix}: suggested_fix must be a string")

        # Validate confidence_score
        confidence_score = issue.get("confidence_score")
        if confidence_score is not None:
            try:
                score = float(confidence_score)
                if not (0.0 <= score <= 1.0):
                    errors.append(
                        f"{prefix}: confidence_score {score} out of range [0.0, 1.0]"
                    )
            except (TypeError, ValueError):
                errors.append(
                    f"{prefix}: confidence_score must be a number, got '{confidence_score}'"
                )

        # Validate optional page_number
        page_number = issue.get("page_number")
        if page_number is not None:
            try:
                page = int(page_number)
                if page < 1:
                    errors.append(f"{prefix}: page_number must be >= 1")
            except (TypeError, ValueError):
                errors.append(f"{prefix}: page_number must be an integer")

        return errors

    def check_grounding(
        self,
        issue: Dict[str, Any],
        retrieved_chunks: List[str],
    ) -> bool:
        """
        Verify that the clause text in an issue appears in the retrieved context.

        Uses fuzzy string matching to handle minor OCR/formatting differences.

        Args:
            issue: Issue dictionary containing 'clause_text'
            retrieved_chunks: List of retrieved context strings

        Returns:
            True if the clause is grounded in context, False otherwise
        """
        clause_text = issue.get("clause_text", "").strip()
        if not clause_text or not retrieved_chunks:
            return False

        # Normalize the clause text for comparison
        normalized_clause = self._normalize_text(clause_text)

        if not normalized_clause:
            return False

        # Check against each retrieved chunk
        for chunk in retrieved_chunks:
            if not chunk:
                continue

            normalized_chunk = self._normalize_text(chunk)

            # Direct substring check (fastest)
            if normalized_clause in normalized_chunk:
                return True

            # Check if a significant portion of the clause appears in the chunk
            if self._rapidfuzz_available:
                if self._fuzzy_match(normalized_clause, normalized_chunk):
                    return True
            else:
                if self._basic_match(normalized_clause, normalized_chunk):
                    return True

        # Log grounding failure
        logger.debug(
            f"Grounding check failed for clause: '{clause_text[:80]}...'"
        )
        return False

    def _normalize_text(self, text: str) -> str:
        """Normalize text for comparison."""
        # Convert to lowercase
        text = text.lower()
        # Remove extra whitespace
        text = re.sub(r"\s+", " ", text)
        # Remove punctuation that might differ
        text = re.sub(r"[\"\'`]", "", text)
        return text.strip()

    def _fuzzy_match(self, clause: str, chunk: str) -> bool:
        """
        Use rapidfuzz for fuzzy string matching.

        Tries multiple matching strategies:
        1. Full string partial ratio (clause is substring of chunk)
        2. Token set ratio (order-independent word matching)
        3. Sliding window on long clauses
        """
        from rapidfuzz import fuzz

        # Strategy 1: Partial ratio (is clause a substring-like match?)
        partial_ratio = fuzz.partial_ratio(clause, chunk) / 100.0
        if partial_ratio >= self.grounding_threshold:
            return True

        # Strategy 2: Token set ratio (handles word reordering)
        token_ratio = fuzz.token_set_ratio(clause, chunk) / 100.0
        if token_ratio >= self.grounding_threshold:
            return True

        # Strategy 3: For long clauses, check if key phrases match
        if len(clause) > 200:
            # Split into overlapping segments and check each
            segment_size = 100
            for i in range(0, len(clause) - segment_size, segment_size // 2):
                segment = clause[i:i + segment_size]
                seg_ratio = fuzz.partial_ratio(segment, chunk) / 100.0
                if seg_ratio >= self.grounding_threshold:
                    return True

        return False

    def _basic_match(self, clause: str, chunk: str) -> bool:
        """
        Basic string matching fallback when rapidfuzz is not available.

        Checks if at least threshold% of words in the clause appear in the chunk.
        """
        clause_words = set(clause.split())
        chunk_words = set(chunk.split())

        if not clause_words:
            return False

        overlap = clause_words & chunk_words
        ratio = len(overlap) / len(clause_words)
        return ratio >= self.grounding_threshold

    def check_confidence(
        self,
        issue: Dict[str, Any],
        threshold: Optional[float] = None,
    ) -> bool:
        """
        Check if an issue meets the minimum confidence threshold.

        Args:
            issue: Issue dictionary with 'confidence_score'
            threshold: Override confidence threshold (uses instance default if None)

        Returns:
            True if confidence meets threshold, False otherwise
        """
        effective_threshold = threshold if threshold is not None else self.confidence_threshold

        try:
            score = float(issue.get("confidence_score", 0.0))
            return score >= effective_threshold
        except (TypeError, ValueError):
            return False

    def normalize_issue(self, issue: Dict[str, Any]) -> Dict[str, Any]:
        """
        Normalize and clean a single issue dictionary.

        Fixes common LLM output formatting issues:
        - Uppercase enum values
        - Convert confidence score to float
        - Strip whitespace from string fields
        - Set defaults for optional fields
        """
        normalized = dict(issue)

        # Uppercase enum values
        if "risk_level" in normalized and isinstance(normalized["risk_level"], str):
            normalized["risk_level"] = normalized["risk_level"].upper().strip()

        if "clause_type" in normalized and isinstance(normalized["clause_type"], str):
            clause_type = normalized["clause_type"].upper().strip()
            # Map common variations
            type_aliases = {
                "TERMINATION AND EXPIRY": "TERMINATION",
                "TERM AND TERMINATION": "TERMINATION",
                "NON-COMPETE": "NON_COMPETE",
                "NON COMPETE": "NON_COMPETE",
                "IP": "INTELLECTUAL_PROPERTY",
                "INTELLECTUAL PROPERTY": "INTELLECTUAL_PROPERTY",
                "DISPUTE": "DISPUTE_RESOLUTION",
                "ARBITRATION": "DISPUTE_RESOLUTION",
                "JURISDICTION": "GOVERNING_LAW",
                "GOVERNING": "GOVERNING_LAW",
            }
            normalized["clause_type"] = type_aliases.get(clause_type, clause_type)
            if normalized["clause_type"] not in VALID_CLAUSE_TYPES:
                normalized["clause_type"] = "OTHER"

        # Convert confidence score
        if "confidence_score" in normalized:
            try:
                score = float(normalized["confidence_score"])
                normalized["confidence_score"] = max(0.0, min(1.0, score))
            except (TypeError, ValueError):
                normalized["confidence_score"] = 0.5

        # Strip string fields
        for field in ["clause_text", "explanation", "suggested_fix", "section"]:
            if field in normalized and isinstance(normalized[field], str):
                normalized[field] = normalized[field].strip()

        # Ensure optional fields have defaults
        normalized.setdefault("page_number", None)
        normalized.setdefault("section", None)
        normalized.setdefault("grounded", True)

        return normalized

    def validate_output(
        self,
        analysis_output: Dict[str, Any],
        retrieved_chunks: List[str],
        threshold: Optional[float] = None,
    ) -> Tuple[Dict[str, Any], List[str]]:
        """
        Run the full validation pipeline on LLM analysis output.

        Pipeline:
        1. JSON schema validation
        2. Normalize each issue
        3. Grounding check (verify clause text appears in context)
        4. Confidence check (filter low-confidence issues)

        Args:
            analysis_output: Raw LLM analysis output dict
            retrieved_chunks: Retrieved context chunks
            threshold: Override confidence threshold

        Returns:
            Tuple of (validated_output_dict, list_of_warnings)
        """
        warnings = []
        effective_threshold = threshold if threshold is not None else self.confidence_threshold

        # Step 1: Schema validation
        is_valid, schema_errors = self.validate_json_schema(analysis_output)
        if not is_valid:
            warnings.extend([f"Schema: {e}" for e in schema_errors])
            logger.warning(f"Schema validation issues: {schema_errors}")

        issues = analysis_output.get("issues", [])
        if not isinstance(issues, list):
            return {"issues": [], "grounded": False}, warnings + ["No valid issues found"]

        # Step 2: Normalize issues
        normalized_issues = []
        for issue in issues:
            if isinstance(issue, dict):
                normalized_issues.append(self.normalize_issue(issue))

        # Step 3: Grounding checks
        grounded_issues = []
        ungrounded_count = 0
        for issue in normalized_issues:
            is_grounded = self.check_grounding(issue, retrieved_chunks)
            issue["grounded"] = is_grounded

            if not is_grounded:
                ungrounded_count += 1
                warnings.append(
                    f"Ungrounded issue: clause_type={issue.get('clause_type')} "
                    f"- clause text not found in context"
                )
                # Keep ungrounded issues but mark them
                logger.warning(
                    f"Ungrounded issue detected: {issue.get('clause_text', '')[:60]}"
                )

            grounded_issues.append(issue)

        if ungrounded_count > 0:
            warnings.append(
                f"{ungrounded_count}/{len(normalized_issues)} issues "
                f"could not be verified against retrieved context"
            )

        # Step 4: Confidence filter
        confident_issues = []
        low_confidence_count = 0
        for issue in grounded_issues:
            if self.check_confidence(issue, effective_threshold):
                confident_issues.append(issue)
            else:
                low_confidence_count += 1
                warnings.append(
                    f"Low confidence issue filtered: {issue.get('clause_type')} "
                    f"(score={issue.get('confidence_score', 0):.2f} < {effective_threshold:.2f})"
                )

        if low_confidence_count > 0:
            warnings.append(
                f"{low_confidence_count} issues filtered due to low confidence score"
            )

        # Determine overall grounding status
        all_grounded = ungrounded_count == 0 and len(confident_issues) > 0
        partially_grounded = ungrounded_count < len(confident_issues)

        validated_output = {
            "issues": confident_issues,
            "grounded": all_grounded,
            "partially_grounded": partially_grounded,
            "total_before_filter": len(normalized_issues),
            "total_after_filter": len(confident_issues),
        }

        logger.info(
            f"Validation complete: {len(confident_issues)}/{len(normalized_issues)} issues passed "
            f"(grounded={all_grounded}, {ungrounded_count} ungrounded, "
            f"{low_confidence_count} low-confidence)"
        )

        return validated_output, warnings

    def check_hallucination_indicators(
        self,
        issue: Dict[str, Any],
        document_text: str,
    ) -> Tuple[bool, List[str]]:
        """
        Check for common hallucination indicators in an issue.

        Looks for:
        - Very specific numbers/dates not in original text
        - References to parties/entities not mentioned in document
        - Clause text longer than any actual excerpt

        Args:
            issue: Issue dictionary
            document_text: Original document text

        Returns:
            Tuple of (has_hallucination_indicators, list_of_concerns)
        """
        concerns = []
        clause_text = issue.get("clause_text", "")

        # Check if clause text is unreasonably long (likely generated)
        if len(clause_text) > 1000:
            concerns.append(
                f"clause_text is unusually long ({len(clause_text)} chars) - "
                "may be generated rather than extracted"
            )

        # Check for specific dollar amounts in explanation not in original
        explanation = issue.get("explanation", "")
        dollar_pattern = r"\$[\d,]+(?:\.\d{2})?"
        explanation_amounts = re.findall(dollar_pattern, explanation)
        doc_amounts = re.findall(dollar_pattern, document_text)

        for amount in explanation_amounts:
            if amount not in doc_amounts:
                concerns.append(
                    f"Amount '{amount}' in explanation not found in original document"
                )

        # Check for date references not in original
        date_pattern = r"\b(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s+\d{4}\b"
        explanation_dates = re.findall(date_pattern, explanation, re.IGNORECASE)
        doc_dates = re.findall(date_pattern, document_text, re.IGNORECASE)

        for date in explanation_dates:
            if date not in doc_dates:
                concerns.append(
                    f"Date '{date}' in explanation not found in original document"
                )

        has_indicators = len(concerns) > 0
        if has_indicators:
            logger.warning(f"Hallucination indicators detected: {concerns}")

        return has_indicators, concerns
