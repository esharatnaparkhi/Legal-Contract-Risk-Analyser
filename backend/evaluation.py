"""
RAGAS evaluation module for the Legal Contract Risk Analyzer.

Evaluates the quality of the RAG pipeline using standard RAGAS metrics
and logs results to MLflow for experiment tracking.
"""

import json
import logging
import time
import uuid
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)


class RAGASEvaluator:
    """
    Evaluates RAG pipeline quality using RAGAS metrics and logs to MLflow.

    Metrics evaluated:
    - faithfulness: How factually consistent the answer is with the context
    - answer_relevancy: How pertinent the answer is to the question
    - context_precision: What fraction of retrieved context is relevant
    - context_recall: What fraction of ground truth is covered by context
    """

    def __init__(
        self,
        mlflow_tracking_uri: str = "http://localhost:5000",
        experiment_name: str = "legal-contract-risk-analyzer",
    ):
        """
        Initialize the evaluator.

        Args:
            mlflow_tracking_uri: MLflow tracking server URI
            experiment_name: MLflow experiment name for logging
        """
        self.mlflow_tracking_uri = mlflow_tracking_uri
        self.experiment_name = experiment_name
        self._mlflow_available = self._setup_mlflow()
        self._ragas_available = self._check_ragas()

    def _setup_mlflow(self) -> bool:
        """Set up MLflow tracking."""
        try:
            import mlflow
            mlflow.set_tracking_uri(self.mlflow_tracking_uri)
            try:
                experiment = mlflow.get_experiment_by_name(self.experiment_name)
                if experiment is None:
                    mlflow.create_experiment(self.experiment_name)
                mlflow.set_experiment(self.experiment_name)
                logger.info(f"MLflow initialized: experiment='{self.experiment_name}'")
            except Exception as e:
                logger.warning(f"MLflow experiment setup warning: {e}")
            return True
        except ImportError:
            logger.warning("MLflow not installed. Metrics will be logged locally only.")
            return False
        except Exception as e:
            logger.warning(f"MLflow setup failed: {e}. Continuing without MLflow.")
            return False

    def _check_ragas(self) -> bool:
        """Check if RAGAS is available."""
        try:
            import ragas
            logger.info("RAGAS library available")
            return True
        except ImportError:
            logger.warning(
                "RAGAS not installed. Evaluation will use fallback metrics. "
                "Install with: pip install ragas"
            )
            return False

    def evaluate(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dict[str, float]:
        """
        Run RAGAS evaluation on a set of Q&A pairs with context.

        Args:
            questions: List of evaluation questions
            answers: List of model-generated answers
            contexts: List of context lists (one list per question)
            ground_truths: List of ground truth answers

        Returns:
            Dictionary of metric names to scores
        """
        if not questions:
            logger.warning("No evaluation samples provided")
            return self._empty_metrics()

        if len(questions) != len(answers) != len(contexts) != len(ground_truths):
            raise ValueError(
                f"Mismatched lengths: questions={len(questions)}, "
                f"answers={len(answers)}, contexts={len(contexts)}, "
                f"ground_truths={len(ground_truths)}"
            )

        if self._ragas_available:
            return self._run_ragas_evaluation(questions, answers, contexts, ground_truths)
        else:
            logger.info("Running fallback evaluation metrics")
            return self._run_fallback_evaluation(questions, answers, contexts, ground_truths)

    def _run_ragas_evaluation(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dict[str, float]:
        """Run official RAGAS evaluation."""
        try:
            from ragas import evaluate
            from ragas.metrics import (
                faithfulness,
                answer_relevancy,
                context_precision,
                context_recall,
            )
            from datasets import Dataset

            # Build RAGAS dataset
            data = {
                "question": questions,
                "answer": answers,
                "contexts": contexts,
                "ground_truth": ground_truths,
            }
            dataset = Dataset.from_dict(data)

            logger.info(f"Running RAGAS evaluation on {len(questions)} samples")

            result = evaluate(
                dataset,
                metrics=[
                    faithfulness,
                    answer_relevancy,
                    context_precision,
                    context_recall,
                ],
            )

            metrics = {
                "faithfulness": float(result.get("faithfulness", 0.0)),
                "answer_relevancy": float(result.get("answer_relevancy", 0.0)),
                "context_precision": float(result.get("context_precision", 0.0)),
                "context_recall": float(result.get("context_recall", 0.0)),
            }

            # Compute overall score as mean of all metrics
            metrics["overall_score"] = sum(metrics.values()) / len(metrics)

            logger.info(f"RAGAS evaluation complete: {metrics}")
            return metrics

        except Exception as e:
            logger.error(f"RAGAS evaluation error: {e}", exc_info=True)
            logger.info("Falling back to heuristic evaluation")
            return self._run_fallback_evaluation(questions, answers, contexts, ground_truths)

    def _run_fallback_evaluation(
        self,
        questions: List[str],
        answers: List[str],
        contexts: List[List[str]],
        ground_truths: List[str],
    ) -> Dict[str, float]:
        """
        Heuristic-based evaluation when RAGAS is not available.

        Approximations:
        - faithfulness: Overlap between answer tokens and context tokens
        - answer_relevancy: Overlap between answer tokens and question tokens
        - context_precision: Ratio of context relevant to the question
        - context_recall: Coverage of ground truth keywords in context
        """
        import re

        def tokenize(text: str) -> set:
            return set(re.findall(r"\b\w{3,}\b", text.lower()))

        faithfulness_scores = []
        relevancy_scores = []
        precision_scores = []
        recall_scores = []

        for q, a, ctxs, gt in zip(questions, answers, contexts, ground_truths):
            answer_tokens = tokenize(a)
            question_tokens = tokenize(q)
            gt_tokens = tokenize(gt)
            context_tokens = tokenize(" ".join(ctxs))

            # Faithfulness: fraction of answer tokens in context
            if answer_tokens:
                faith = len(answer_tokens & context_tokens) / len(answer_tokens)
            else:
                faith = 0.0
            faithfulness_scores.append(faith)

            # Answer relevancy: fraction of answer tokens in question
            if answer_tokens:
                rel = len(answer_tokens & question_tokens) / len(answer_tokens)
            else:
                rel = 0.0
            relevancy_scores.append(min(rel * 3, 1.0))  # scale up

            # Context precision: fraction of context relevant to question
            if context_tokens:
                prec = len(context_tokens & question_tokens) / max(len(question_tokens), 1)
            else:
                prec = 0.0
            precision_scores.append(min(prec, 1.0))

            # Context recall: fraction of ground truth covered by context
            if gt_tokens:
                rec = len(gt_tokens & context_tokens) / len(gt_tokens)
            else:
                rec = 0.0
            recall_scores.append(rec)

        def safe_mean(scores):
            return round(sum(scores) / len(scores), 4) if scores else 0.0

        metrics = {
            "faithfulness": safe_mean(faithfulness_scores),
            "answer_relevancy": safe_mean(relevancy_scores),
            "context_precision": safe_mean(precision_scores),
            "context_recall": safe_mean(recall_scores),
        }
        metrics["overall_score"] = safe_mean(list(metrics.values()))

        logger.info(f"Fallback evaluation complete: {metrics}")
        return metrics

    def _empty_metrics(self) -> Dict[str, float]:
        return {
            "faithfulness": 0.0,
            "answer_relevancy": 0.0,
            "context_precision": 0.0,
            "context_recall": 0.0,
            "overall_score": 0.0,
        }

    def log_experiment(
        self,
        metrics: Dict[str, float],
        params: Optional[Dict[str, Any]] = None,
        run_name: Optional[str] = None,
        artifacts: Optional[Dict[str, Any]] = None,
    ) -> Optional[str]:
        """
        Log evaluation metrics and parameters to MLflow.

        Args:
            metrics: Dictionary of metric names to values
            params: Optional dictionary of run parameters
            run_name: Optional name for the MLflow run
            artifacts: Optional dictionary of artifact names to data

        Returns:
            MLflow run_id string, or None if MLflow unavailable
        """
        run_id = None

        if self._mlflow_available:
            try:
                import mlflow

                run_name = run_name or f"eval-{int(time.time())}"

                with mlflow.start_run(run_name=run_name) as run:
                    run_id = run.info.run_id

                    # Log metrics
                    for name, value in metrics.items():
                        if isinstance(value, (int, float)):
                            mlflow.log_metric(name, float(value))

                    # Log parameters
                    if params:
                        for name, value in params.items():
                            mlflow.log_param(name, str(value)[:250])

                    # Log artifacts as JSON
                    if artifacts:
                        for artifact_name, data in artifacts.items():
                            artifact_path = f"/tmp/{artifact_name}.json"
                            with open(artifact_path, "w") as f:
                                json.dump(data, f, indent=2, default=str)
                            mlflow.log_artifact(artifact_path)

                    logger.info(
                        f"MLflow run logged: run_id={run_id}, "
                        f"metrics={list(metrics.keys())}"
                    )

            except Exception as e:
                logger.error(f"MLflow logging error: {e}", exc_info=True)
        else:
            # Log locally
            logger.info(f"[LOCAL] Evaluation metrics ({run_name}):")
            for name, value in metrics.items():
                logger.info(f"  {name}: {value}")

            if params:
                logger.info(f"[LOCAL] Parameters: {params}")

        return run_id

    def create_test_dataset(
        self,
        contract_text: str,
        issues: List[Dict[str, Any]],
    ) -> Dict[str, List]:
        """
        Generate a RAGAS-compatible evaluation dataset from analysis results.

        Creates question-answer pairs based on identified risk issues,
        using the contract text as the ground truth source.

        Args:
            contract_text: Original contract text
            issues: List of identified risk issues

        Returns:
            Dictionary with keys: questions, answers, contexts, ground_truths
        """
        questions = []
        answers = []
        contexts = []
        ground_truths = []

        # Generate Q&A pairs from issues
        qa_templates = [
            (
                "What are the main liability risks in this contract?",
                "What are the main liability risks in this contract?",
                "LIABILITY",
            ),
            (
                "Are there any problematic indemnification clauses?",
                "Are there any problematic indemnification clauses?",
                "INDEMNIFICATION",
            ),
            (
                "What are the termination provisions and associated risks?",
                "What are the termination provisions and associated risks?",
                "TERMINATION",
            ),
            (
                "What confidentiality obligations does this contract impose?",
                "What confidentiality obligations does this contract impose?",
                "CONFIDENTIALITY",
            ),
            (
                "What payment terms and penalties are included?",
                "What payment terms and penalties are included?",
                "PAYMENT",
            ),
            (
                "Are there any intellectual property ownership concerns?",
                "Are there any intellectual property ownership concerns?",
                "INTELLECTUAL_PROPERTY",
            ),
        ]

        # Group issues by clause type
        issues_by_type: Dict[str, List] = {}
        for issue in issues:
            clause_type = issue.get("clause_type", "OTHER")
            if clause_type not in issues_by_type:
                issues_by_type[clause_type] = []
            issues_by_type[clause_type].append(issue)

        # Create Q&A pairs for each clause type with issues
        for question_template, _, clause_type in qa_templates:
            relevant_issues = issues_by_type.get(clause_type, [])

            # Build answer from issues
            if relevant_issues:
                answer_parts = []
                for issue in relevant_issues[:2]:  # Max 2 issues per question
                    answer_parts.append(
                        f"{issue.get('risk_level', 'UNKNOWN')} risk: "
                        f"{issue.get('explanation', 'No explanation')} "
                        f"Suggested fix: {issue.get('suggested_fix', 'N/A')}"
                    )
                answer = " | ".join(answer_parts)
                ground_truth = answer
            else:
                answer = f"No significant {clause_type.lower()} risks identified."
                ground_truth = f"No significant {clause_type.lower()} risks were found in this contract."

            # Build context from relevant clause texts
            context_parts = []
            for issue in relevant_issues[:3]:
                clause_text = issue.get("clause_text", "")
                if clause_text:
                    context_parts.append(clause_text)

            # Add some contract text snippets as context
            contract_snippets = self._extract_relevant_snippets(
                contract_text, clause_type, max_snippets=2
            )
            context_parts.extend(contract_snippets)

            if not context_parts:
                context_parts = [contract_text[:500]]

            questions.append(question_template)
            answers.append(answer)
            contexts.append(context_parts[:4])  # Max 4 context chunks
            ground_truths.append(ground_truth)

        # Add a general summary question
        if issues:
            total = len(issues)
            high_risk = sum(
                1 for i in issues
                if i.get("risk_level") in ("HIGH", "CRITICAL")
            )
            questions.append("What is the overall risk level of this contract?")
            answers.append(
                f"This contract has {total} identified risk issues, "
                f"with {high_risk} high or critical severity. "
                f"Key concerns include: "
                + ", ".join(
                    set(i.get("clause_type", "OTHER") for i in issues[:5])
                )
            )
            contexts.append([contract_text[:1000]])
            ground_truths.append(
                f"The contract contains {total} risk issues requiring attention."
            )

        return {
            "questions": questions,
            "answers": answers,
            "contexts": contexts,
            "ground_truths": ground_truths,
        }

    def _extract_relevant_snippets(
        self,
        text: str,
        clause_type: str,
        max_snippets: int = 2,
    ) -> List[str]:
        """Extract text snippets relevant to a clause type."""
        import re

        keyword_map = {
            "LIABILITY": ["liability", "damages", "consequential"],
            "INDEMNIFICATION": ["indemnif", "hold harmless", "defend"],
            "TERMINATION": ["terminat", "cancell", "expir"],
            "CONFIDENTIALITY": ["confidential", "non-disclosure", "proprietary"],
            "PAYMENT": ["payment", "invoice", "fee", "penalty"],
            "INTELLECTUAL_PROPERTY": ["intellectual property", "copyright", "patent", "ip"],
            "DISPUTE_RESOLUTION": ["arbitration", "dispute", "jurisdiction"],
            "NON_COMPETE": ["non-compete", "non-solicitation", "competing"],
        }

        keywords = keyword_map.get(clause_type, [])
        snippets = []

        for keyword in keywords:
            pattern = re.compile(r".{0,100}" + re.escape(keyword) + r".{0,200}", re.IGNORECASE)
            matches = pattern.findall(text)
            for match in matches[:1]:
                if match.strip() and match.strip() not in snippets:
                    snippets.append(match.strip())
                    if len(snippets) >= max_snippets:
                        return snippets

        return snippets

    def run_full_evaluation(
        self,
        contract_text: str,
        issues: List[Dict[str, Any]],
        run_name: Optional[str] = None,
        additional_params: Optional[Dict[str, Any]] = None,
    ) -> Tuple[Dict[str, float], Optional[str]]:
        """
        Run a complete evaluation cycle: create dataset, evaluate, log to MLflow.

        Args:
            contract_text: Original contract text
            issues: List of identified risk issues from analysis
            run_name: Optional MLflow run name
            additional_params: Optional additional parameters to log

        Returns:
            Tuple of (metrics_dict, mlflow_run_id)
        """
        logger.info("Starting full RAGAS evaluation cycle")

        # Create evaluation dataset
        dataset = self.create_test_dataset(contract_text, issues)

        if not dataset["questions"]:
            logger.warning("Empty evaluation dataset generated")
            return self._empty_metrics(), None

        # Run evaluation
        metrics = self.evaluate(
            questions=dataset["questions"],
            answers=dataset["answers"],
            contexts=dataset["contexts"],
            ground_truths=dataset["ground_truths"],
        )

        # Prepare parameters to log
        params = {
            "num_issues": len(issues),
            "num_eval_samples": len(dataset["questions"]),
            "contract_length": len(contract_text),
            "ragas_available": self._ragas_available,
        }
        if additional_params:
            params.update(additional_params)

        # Log to MLflow
        run_id = self.log_experiment(
            metrics=metrics,
            params=params,
            run_name=run_name or f"contract-eval-{str(uuid.uuid4())[:8]}",
            artifacts={"eval_dataset": dataset},
        )

        return metrics, run_id


# ---------------------------------------------------------------------------
# Convenience function for quick evaluation
# ---------------------------------------------------------------------------

def create_sample_evaluation_data() -> Dict[str, List]:
    """
    Create sample evaluation data for testing the evaluation pipeline.

    Returns:
        Dictionary with sample questions, answers, contexts, and ground truths
    """
    questions = [
        "What are the liability limitations in this contract?",
        "Does this contract contain broad indemnification requirements?",
        "What are the termination clauses in this agreement?",
        "Are there any concerning payment penalty clauses?",
    ]

    answers = [
        "The contract contains an unlimited liability clause with no cap on damages, "
        "exposing the party to potentially catastrophic financial risk.",
        "Yes, the contract includes a broad indemnification clause requiring the party to "
        "defend and hold harmless against all third-party claims without limitation.",
        "The contract allows termination for convenience with only 5 days notice, "
        "which is unusually short and provides insufficient protection.",
        "The contract includes automatic 1.5% monthly interest on late payments and "
        "an automatic renewal clause with only a 15-day cancellation window.",
    ]

    contexts = [
        [
            "Party A shall have unlimited liability for all damages arising from this agreement, "
            "including consequential, incidental, and punitive damages.",
            "In no event shall either party's liability be limited in any way whatsoever.",
        ],
        [
            "Party B shall indemnify, defend, and hold harmless Party A and its officers, "
            "directors, employees, agents from any and all third-party claims, damages, losses.",
            "This indemnification obligation shall survive termination of the agreement.",
        ],
        [
            "Either party may terminate this agreement for convenience upon 5 days written notice.",
            "Upon termination, all pending payment obligations become immediately due.",
        ],
        [
            "Late payments shall accrue interest at 1.5% per month (18% annually).",
            "This agreement shall automatically renew for successive one-year terms unless "
            "cancelled with 15 days written notice prior to renewal.",
        ],
    ]

    ground_truths = [
        "The contract has unlimited liability with no damage cap, representing critical risk.",
        "The contract contains broad one-sided indemnification without mutual obligation.",
        "Termination for convenience with only 5 days notice creates high risk.",
        "High interest rates on late payment and auto-renewal with short cancellation window.",
    ]

    return {
        "questions": questions,
        "answers": answers,
        "contexts": contexts,
        "ground_truths": ground_truths,
    }
