"""
LoRA/QLoRA Fine-tuning Pipeline for Legal Contract Risk Analysis.

This module provides a complete fine-tuning workflow for adapting large language
models to the legal contract risk analysis domain using parameter-efficient
fine-tuning (PEFT) with LoRA/QLoRA adapters.

Key features:
- 4-bit quantization via BitsAndBytes (QLoRA)
- LoRA adapters targeting attention projections
- Instruction-following prompt formatting
- SFTTrainer from trl for supervised fine-tuning
- Evaluation with perplexity and classification accuracy
- Adapter saving and merging utilities

Usage:
    python finetuning.py

This will run the full fine-tuning demo with synthetic data.
"""

import json
import logging
import os
import random
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)
logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)

# ---------------------------------------------------------------------------
# Training configuration dataclass
# ---------------------------------------------------------------------------

@dataclass
class FineTuningConfig:
    """Configuration for LoRA/QLoRA fine-tuning."""

    # Model settings
    base_model: str = "mistralai/Mistral-7B-Instruct-v0.2"
    output_dir: str = "./finetuned_legal_model"
    use_4bit: bool = True
    use_8bit: bool = False  # Alternative quantization

    # LoRA settings
    lora_r: int = 16
    lora_alpha: int = 32
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(
        default_factory=lambda: ["q_proj", "v_proj", "k_proj", "o_proj"]
    )
    lora_bias: str = "none"
    lora_task_type: str = "CAUSAL_LM"

    # Training hyperparameters
    num_train_epochs: int = 2
    per_device_train_batch_size: int = 2
    per_device_eval_batch_size: int = 2
    gradient_accumulation_steps: int = 4
    learning_rate: float = 1e-4
    weight_decay: float = 0.001
    max_grad_norm: float = 0.3
    warmup_ratio: float = 0.03
    lr_scheduler_type: str = "cosine"
    max_seq_length: int = 1024

    # Training features
    gradient_checkpointing: bool = True
    fp16: bool = True
    bf16: bool = False  # Use bf16 on Ampere+
    optim: str = "paged_adamw_32bit"
    save_steps: int = 25
    logging_steps: int = 10
    eval_steps: int = 25

    # Dataset settings
    train_split: float = 0.85
    val_split: float = 0.10
    test_split: float = 0.05


# ---------------------------------------------------------------------------
# Prompt templates
# ---------------------------------------------------------------------------

INSTRUCTION_TEMPLATE = """You are an expert legal analyst. Analyze the following legal clause and identify all risks.

### Legal Clause:
{clause}

### Analysis (JSON format):
{analysis}"""

INFERENCE_TEMPLATE = """You are an expert legal analyst. Analyze the following legal clause and identify all risks.

### Legal Clause:
{clause}

### Analysis (JSON format):
"""

RISK_ANALYSIS_SCHEMA = {
    "clause_type": "string (LIABILITY|INDEMNIFICATION|TERMINATION|CONFIDENTIALITY|PAYMENT|INTELLECTUAL_PROPERTY|DISPUTE_RESOLUTION|NON_COMPETE|OTHER)",
    "risk_level": "string (LOW|MEDIUM|HIGH|CRITICAL)",
    "explanation": "string (detailed risk explanation)",
    "suggested_fix": "string (specific recommendation)",
    "confidence_score": "float (0.0-1.0)",
}


# ---------------------------------------------------------------------------
# Synthetic dataset generation
# ---------------------------------------------------------------------------

def create_synthetic_dataset(num_samples: int = 200) -> List[Dict[str, Any]]:
    """
    Generate synthetic legal clause training data for fine-tuning.

    Creates a diverse dataset of legal clauses paired with structured
    risk analysis annotations.

    Args:
        num_samples: Number of training samples to generate

    Returns:
        List of dicts with 'clause' and 'analysis' keys
    """
    samples = []

    # ----------------------------------------------------------------
    # Template library: (clause_template, analysis_dict)
    # ----------------------------------------------------------------

    templates = [
        # ===== LIABILITY =====
        (
            "Party A shall have no limit on its liability to Party B and shall be responsible "
            "for all direct, indirect, consequential, incidental, special, and punitive damages "
            "arising out of or related to this Agreement, regardless of the form of action.",
            {
                "clause_type": "LIABILITY",
                "risk_level": "CRITICAL",
                "explanation": (
                    "This clause imposes unlimited liability with no damage cap, "
                    "exposing Party A to catastrophic financial risk including punitive damages. "
                    "The lack of any limitation on consequential or incidental damages is "
                    "particularly dangerous in commercial contracts."
                ),
                "suggested_fix": (
                    "Add a liability cap equal to the total fees paid in the preceding 12 months. "
                    "Exclude consequential, incidental, and punitive damages from both parties' "
                    "liability. Insert mutual limitation clause: 'IN NO EVENT SHALL EITHER PARTY "
                    "BE LIABLE FOR INDIRECT, CONSEQUENTIAL, OR PUNITIVE DAMAGES.'"
                ),
                "confidence_score": 0.97,
            },
        ),
        (
            "Each party's total cumulative liability to the other party for all claims arising "
            "under or related to this Agreement shall not exceed the greater of (i) the total "
            "amounts paid or payable by Customer in the twelve (12) months immediately preceding "
            "the claim, or (ii) one thousand dollars ($1,000).",
            {
                "clause_type": "LIABILITY",
                "risk_level": "MEDIUM",
                "explanation": (
                    "The liability cap is reasonable but may be too low for high-value engagements. "
                    "The $1,000 floor is inadequate for enterprise contracts. The cap applies "
                    "cumulatively to all claims, which could deplete protection quickly."
                ),
                "suggested_fix": (
                    "Increase the minimum floor to at least the contract value or $50,000. "
                    "Consider carving out IP infringement, gross negligence, and willful "
                    "misconduct from the cap. Ensure the cap applies per-incident or annually."
                ),
                "confidence_score": 0.82,
            },
        ),
        # ===== INDEMNIFICATION =====
        (
            "Customer shall indemnify, defend, and hold harmless Provider and its officers, "
            "directors, employees, agents, successors, and assigns from and against any and all "
            "third-party claims, damages, losses, liabilities, costs, and expenses (including "
            "reasonable attorneys' fees) arising out of or related to Customer's use of the "
            "Services, regardless of whether such claims arise from negligence or strict liability.",
            {
                "clause_type": "INDEMNIFICATION",
                "risk_level": "HIGH",
                "explanation": (
                    "This one-sided indemnification clause places all risk on the Customer. "
                    "The 'regardless of negligence' language is particularly problematic as it "
                    "requires Customer to indemnify even for Provider's own negligence. The "
                    "scope is extremely broad covering 'any and all' claims without limitation."
                ),
                "suggested_fix": (
                    "Make indemnification mutual. Remove 'regardless of negligence' language. "
                    "Narrow to claims arising from Customer's material breach or gross negligence. "
                    "Add: 'Customer's indemnification obligations shall not apply to claims "
                    "arising from Provider's gross negligence or willful misconduct.'"
                ),
                "confidence_score": 0.91,
            },
        ),
        (
            "Each party agrees to indemnify and hold harmless the other party from and against "
            "claims arising from its own gross negligence or willful misconduct. Neither party "
            "shall be required to indemnify the other for claims arising from the indemnified "
            "party's own negligence.",
            {
                "clause_type": "INDEMNIFICATION",
                "risk_level": "LOW",
                "explanation": (
                    "This is a well-balanced mutual indemnification clause limited to gross "
                    "negligence and willful misconduct. The carve-out for self-caused negligence "
                    "is appropriate and protects both parties fairly."
                ),
                "suggested_fix": (
                    "This clause is generally reasonable. Consider adding intellectual property "
                    "infringement indemnification and specifying notice requirements for "
                    "indemnification claims to ensure timely resolution."
                ),
                "confidence_score": 0.78,
            },
        ),
        # ===== TERMINATION =====
        (
            "Provider may terminate this Agreement immediately upon written notice to Customer "
            "for any reason or no reason whatsoever, at Provider's sole and absolute discretion.",
            {
                "clause_type": "TERMINATION",
                "risk_level": "CRITICAL",
                "explanation": (
                    "This clause grants Provider an absolute unilateral termination right with "
                    "zero notice requirement. 'Immediately upon written notice' gives Customer "
                    "no time to transition. 'For any reason or no reason' removes all "
                    "accountability. This creates extreme business continuity risk."
                ),
                "suggested_fix": (
                    "Require minimum 90-day written notice for termination for convenience. "
                    "Add Customer's reciprocal termination right. Include a transition assistance "
                    "period and data return obligations. Specify compensation for in-flight work "
                    "upon early termination."
                ),
                "confidence_score": 0.95,
            },
        ),
        (
            "Either party may terminate this Agreement upon thirty (30) days written notice. "
            "Upon termination, Provider will deliver all Customer data in a machine-readable "
            "format within fifteen (15) business days and will assist with transition for up "
            "to ninety (90) days at Customer's request.",
            {
                "clause_type": "TERMINATION",
                "risk_level": "LOW",
                "explanation": (
                    "This is a balanced termination clause with reasonable notice, data return "
                    "obligations, and transition assistance. The 30-day notice provides adequate "
                    "time to plan. Data return within 15 business days is reasonable."
                ),
                "suggested_fix": (
                    "Consider extending the notice period to 60-90 days for large deployments. "
                    "Specify the machine-readable format for data (e.g., CSV, JSON). "
                    "Clarify whether transition assistance is at no charge or at cost."
                ),
                "confidence_score": 0.73,
            },
        ),
        # ===== CONFIDENTIALITY =====
        (
            "All information disclosed by either party under this Agreement shall be considered "
            "Confidential Information and shall remain confidential in perpetuity, even after "
            "termination of this Agreement. Neither party shall disclose any such information "
            "to any third party for any reason whatsoever.",
            {
                "clause_type": "CONFIDENTIALITY",
                "risk_level": "HIGH",
                "explanation": (
                    "Perpetual confidentiality obligations create indefinite legal exposure. "
                    "The 'for any reason whatsoever' prohibition prevents legally required "
                    "disclosures (court orders, regulatory requirements). The lack of standard "
                    "exceptions (publicly available, independently developed) is unreasonable."
                ),
                "suggested_fix": (
                    "Limit confidentiality to 5 years post-termination. Add standard exceptions: "
                    "publicly available information, independently developed, received from "
                    "third parties, required by law or court order. Include: 'This obligation "
                    "shall not apply to disclosures required by applicable law or regulation.'"
                ),
                "confidence_score": 0.88,
            },
        ),
        # ===== PAYMENT =====
        (
            "All invoices are due and payable within five (5) days of invoice date. "
            "Late payments shall accrue interest at the rate of three percent (3%) per month "
            "(36% per annum). Customer shall be responsible for all collection costs, including "
            "attorneys' fees. Provider may suspend services without notice for any late payment.",
            {
                "clause_type": "PAYMENT",
                "risk_level": "HIGH",
                "explanation": (
                    "36% annual interest rate likely exceeds usury limits in many jurisdictions. "
                    "5-day payment terms are unreasonably short for enterprise invoicing processes. "
                    "Service suspension without notice prevents dispute resolution. One-sided "
                    "attorneys' fee provision exposes Customer to significant legal costs."
                ),
                "suggested_fix": (
                    "Extend payment terms to Net 30 or Net 45. Reduce interest to market rate "
                    "(1% per month maximum). Require 10-business-day notice before suspension. "
                    "Make attorneys' fees mutual: prevailing party in any dispute recovers fees."
                ),
                "confidence_score": 0.90,
            },
        ),
        (
            "Payment terms are Net 45 days from invoice date. Disputed amounts may be withheld "
            "pending good faith resolution. Interest on undisputed overdue amounts shall accrue "
            "at 1% per month. Provider will provide at least 10 business days notice before "
            "suspending services.",
            {
                "clause_type": "PAYMENT",
                "risk_level": "LOW",
                "explanation": (
                    "These payment terms are balanced and commercially reasonable. The dispute "
                    "withholding right protects Customer, 1% monthly interest is standard, and "
                    "advance suspension notice allows dispute resolution."
                ),
                "suggested_fix": (
                    "Consider adding a maximum escalation cap on interest accrual. "
                    "Specify the dispute resolution process timeline. "
                    "Include payment method specifications and currency obligations."
                ),
                "confidence_score": 0.72,
            },
        ),
        # ===== INTELLECTUAL PROPERTY =====
        (
            "All work product, inventions, developments, improvements, and intellectual property "
            "created by Service Provider in connection with this Agreement, including any "
            "pre-existing intellectual property incorporated into deliverables, shall be and "
            "become the sole and exclusive property of Client, and Service Provider hereby "
            "assigns all right, title, and interest therein to Client.",
            {
                "clause_type": "INTELLECTUAL_PROPERTY",
                "risk_level": "CRITICAL",
                "explanation": (
                    "This clause assigns ALL IP to the Client including pre-existing IP. "
                    "Service Provider loses ownership of tools, frameworks, and methodologies "
                    "developed prior to or independent of this engagement. This can destroy "
                    "a service provider's core business assets."
                ),
                "suggested_fix": (
                    "Carve out pre-existing IP and independently developed materials. "
                    "Add: 'Service Provider retains ownership of all Pre-Existing IP. "
                    "Client receives a perpetual license to use Pre-Existing IP solely within "
                    "the deliverables. Deliverables specifically created for Client are work "
                    "made for hire subject to full payment.'"
                ),
                "confidence_score": 0.93,
            },
        ),
        # ===== DISPUTE RESOLUTION =====
        (
            "Any and all disputes arising out of or in connection with this Agreement shall be "
            "finally settled under the Rules of the American Arbitration Association by one "
            "arbitrator appointed in accordance with said Rules. The arbitration shall be "
            "conducted in [Vendor's home city] and the parties waive their right to a jury "
            "trial and to participate in any class action proceeding.",
            {
                "clause_type": "DISPUTE_RESOLUTION",
                "risk_level": "MEDIUM",
                "explanation": (
                    "Mandatory arbitration in vendor's home city creates geographic and cost "
                    "disadvantage. Class action waiver removes consumer protection remedies. "
                    "Jury trial waiver eliminates important legal right. Single arbitrator "
                    "decisions are difficult to appeal."
                ),
                "suggested_fix": (
                    "Negotiate neutral venue (plaintiff's location or agreed neutral city). "
                    "Preserve right to seek injunctive relief in court. Remove class action waiver "
                    "or make it mutual. Consider mediation first before arbitration. "
                    "Specify arbitration costs and fee allocation."
                ),
                "confidence_score": 0.81,
            },
        ),
        # ===== NON-COMPETE =====
        (
            "During the term of this Agreement and for a period of three (3) years following "
            "termination, Service Provider shall not, directly or indirectly, provide services "
            "to any entity that competes with Client in any market in which Client operates "
            "or has operated during the preceding five (5) years, worldwide.",
            {
                "clause_type": "NON_COMPETE",
                "risk_level": "CRITICAL",
                "explanation": (
                    "This non-compete is overbroad on three dimensions: (1) 3-year duration is "
                    "excessive, (2) worldwide scope is unenforceable in many jurisdictions, "
                    "(3) any market Client has 'ever operated in' is impossibly broad. "
                    "This clause could prevent Service Provider from working in their industry."
                ),
                "suggested_fix": (
                    "Reduce duration to 12 months maximum. Limit geographic scope to specific "
                    "regions where Service Provider actually worked. Define 'competing' precisely "
                    "with specific named competitors or products. Provide compensation for "
                    "the non-compete period (garden leave)."
                ),
                "confidence_score": 0.94,
            },
        ),
        # ===== FORCE MAJEURE =====
        (
            "Neither party shall be liable for any delay or failure to perform its obligations "
            "under this Agreement to the extent such delay or failure is caused by events beyond "
            "its reasonable control, including acts of God, natural disasters, war, terrorism, "
            "government actions, labor disputes, or internet outages. The affected party must "
            "provide prompt written notice and use best efforts to resume performance.",
            {
                "clause_type": "OTHER",
                "risk_level": "LOW",
                "explanation": (
                    "This is a standard and balanced force majeure clause covering common "
                    "extraordinary events. The notification and resumption requirements are "
                    "reasonable. The 'beyond reasonable control' standard is well-established."
                ),
                "suggested_fix": (
                    "Consider adding a termination right if force majeure extends beyond "
                    "60-90 days. Specify that payment obligations for services already rendered "
                    "survive the force majeure event. Clarify whether COVID-19 or pandemic "
                    "events are included or excluded."
                ),
                "confidence_score": 0.71,
            },
        ),
        # ===== AUTO-RENEWAL =====
        (
            "This Agreement shall automatically renew for successive one (1) year terms unless "
            "either party provides written notice of non-renewal at least seven (7) days prior "
            "to the end of the then-current term. Upon renewal, pricing shall increase by "
            "fifteen percent (15%) above the prior term's rates.",
            {
                "clause_type": "PAYMENT",
                "risk_level": "HIGH",
                "explanation": (
                    "7-day cancellation notice is insufficient to prevent auto-renewal in practice. "
                    "Automatic 15% annual price increase with no negotiation is aggressive. "
                    "Combined effect: Customer is locked in at escalating prices with minimal "
                    "opportunity to negotiate or exit."
                ),
                "suggested_fix": (
                    "Extend cancellation notice to 60-90 days. Cap automatic price increases "
                    "at CPI or 3-5% maximum. Add Customer's right to renegotiate pricing "
                    "before renewal. Require affirmative written renewal or active opt-in "
                    "rather than passive auto-renewal."
                ),
                "confidence_score": 0.87,
            },
        ),
    ]

    # Generate samples by using templates with slight variations
    base_count = len(templates)
    for i in range(num_samples):
        template_idx = i % base_count
        clause, analysis = templates[template_idx]

        # Add slight variation for non-base samples
        if i >= base_count:
            variation_prefixes = [
                "Notwithstanding the foregoing, ",
                "Subject to Section 3 hereof, ",
                "In addition to the above, ",
                "For the avoidance of doubt, ",
                "Without limiting the generality of the foregoing, ",
            ]
            prefix = random.choice(variation_prefixes)
            clause = prefix + clause.lower()[:1] + clause[1:]

            # Slightly adjust confidence for variations
            varied_analysis = dict(analysis)
            varied_analysis["confidence_score"] = round(
                min(1.0, max(0.5, analysis["confidence_score"] + random.uniform(-0.05, 0.05))),
                2,
            )
        else:
            varied_analysis = analysis

        samples.append({
            "clause": clause,
            "analysis": json.dumps(varied_analysis, indent=2),
            "clause_type": varied_analysis["clause_type"],
            "risk_level": varied_analysis["risk_level"],
        })

    random.shuffle(samples)
    logger.info(f"Generated {len(samples)} synthetic training samples")
    return samples


def format_instruction_sample(sample: Dict[str, Any]) -> str:
    """
    Format a training sample as an instruction-following prompt.

    Supports two dataset formats:
      - Real dataset (build_dataset.py): {"input": "Analyze this clause: <text>", "output": {...}}
      - Legacy synthetic format:         {"clause": "<text>", "analysis": {...}}

    Returns:
        Formatted prompt string for instruction fine-tuning
    """
    # Real dataset format produced by build_dataset.py
    if "input" in sample and "output" in sample:
        # Strip the "Analyze this clause: " prefix to get the raw clause text
        input_text = sample["input"]
        clause = input_text.removeprefix("Analyze this clause: ").strip()
        analysis = sample["output"]
        analysis_str = json.dumps(analysis, indent=2) if isinstance(analysis, dict) else str(analysis)
        return INSTRUCTION_TEMPLATE.format(clause=clause, analysis=analysis_str)

    # Legacy synthetic format
    clause = sample["clause"]
    analysis = sample["analysis"]
    analysis_str = json.dumps(analysis, indent=2) if isinstance(analysis, dict) else str(analysis)
    return INSTRUCTION_TEMPLATE.format(clause=clause, analysis=analysis_str)


# ---------------------------------------------------------------------------
# Main fine-tuner class
# ---------------------------------------------------------------------------

class LegalContractFineTuner:
    """
    Complete LoRA/QLoRA fine-tuning pipeline for legal contract analysis.

    Supports:
    - 4-bit (QLoRA) and 8-bit quantization via BitsAndBytes
    - LoRA adapters on attention projection layers
    - SFTTrainer from trl for supervised fine-tuning
    - Model evaluation with perplexity and accuracy
    - Adapter saving and merging into base model
    """

    def __init__(
        self,
        base_model: str = "mistralai/Mistral-7B-Instruct-v0.2",
        output_dir: str = "./finetuned_legal_model",
        use_4bit: bool = True,
        config: Optional[FineTuningConfig] = None,
    ):
        """
        Initialize the fine-tuner.

        Args:
            base_model: HuggingFace model ID or local path
            output_dir: Directory to save fine-tuned adapters
            use_4bit: Enable 4-bit QLoRA quantization
            config: Optional FineTuningConfig override
        """
        self.config = config or FineTuningConfig(
            base_model=base_model,
            output_dir=output_dir,
            use_4bit=use_4bit,
        )
        self.model = None
        self.tokenizer = None
        self.peft_model = None
        self._check_dependencies()

    def _check_dependencies(self):
        """Check that required packages are available."""
        required = {
            "transformers": "transformers",
            "peft": "peft",
            "trl": "trl",
            "torch": "torch",
        }
        missing = []
        for import_name, pkg_name in required.items():
            try:
                __import__(import_name)
            except ImportError:
                missing.append(pkg_name)

        if missing:
            raise ImportError(
                f"Missing required packages for fine-tuning: {', '.join(missing)}. "
                f"Install with: pip install {' '.join(missing)}"
            )

        # Check BitsAndBytes for quantization
        if self.config.use_4bit or self.config.use_8bit:
            try:
                import bitsandbytes
            except ImportError:
                logger.warning(
                    "bitsandbytes not available. Disabling quantization. "
                    "Install with: pip install bitsandbytes"
                )
                self.config.use_4bit = False
                self.config.use_8bit = False

    def setup_model(self) -> Tuple[Any, Any]:
        """
        Load the base model with optional quantization and apply LoRA.

        Steps:
        1. Configure BitsAndBytes quantization (4-bit or 8-bit)
        2. Load base model with quantization config
        3. Load tokenizer and configure padding
        4. Apply LoRA configuration via PEFT
        5. Enable gradient checkpointing

        Returns:
            Tuple of (peft_model, tokenizer)
        """
        import torch
        from transformers import (
            AutoModelForCausalLM,
            AutoTokenizer,
            BitsAndBytesConfig,
        )
        from peft import (
            LoraConfig,
            TaskType,
            get_peft_model,
            prepare_model_for_kbit_training,
        )

        logger.info(f"Loading base model: {self.config.base_model}")

        # ----------------------------------------------------------------
        # Configure quantization
        # ----------------------------------------------------------------
        bnb_config = None
        if self.config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16
                if torch.cuda.is_bf16_supported()
                else torch.float16,
            )
            logger.info("QLoRA: 4-bit NF4 quantization enabled")
        elif self.config.use_8bit:
            bnb_config = BitsAndBytesConfig(load_in_8bit=True)
            logger.info("8-bit quantization enabled")

        # ----------------------------------------------------------------
        # Load tokenizer
        # ----------------------------------------------------------------
        self.tokenizer = AutoTokenizer.from_pretrained(
            self.config.base_model,
            trust_remote_code=True,
            padding_side="right",
        )

        # Add padding token if missing
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.tokenizer.pad_token_id = self.tokenizer.eos_token_id

        logger.info(f"Tokenizer loaded, vocab size: {self.tokenizer.vocab_size}")

        # ----------------------------------------------------------------
        # Load model
        # ----------------------------------------------------------------
        device_map = "auto" if torch.cuda.is_available() else "cpu"
        torch_dtype = (
            torch.bfloat16 if torch.cuda.is_bf16_supported()
            else torch.float16
            if torch.cuda.is_available()
            else torch.float32
        )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.config.base_model,
            quantization_config=bnb_config,
            device_map=device_map,
            torch_dtype=torch_dtype if bnb_config is None else None,
            trust_remote_code=True,
            use_cache=False,  # Disable KV cache for gradient checkpointing
        )

        logger.info(
            f"Base model loaded: {sum(p.numel() for p in self.model.parameters()) / 1e9:.2f}B parameters"
        )

        # ----------------------------------------------------------------
        # Prepare model for k-bit training
        # ----------------------------------------------------------------
        if bnb_config is not None:
            self.model = prepare_model_for_kbit_training(
                self.model,
                use_gradient_checkpointing=self.config.gradient_checkpointing,
            )
            logger.info("Model prepared for k-bit training")

        # ----------------------------------------------------------------
        # Apply LoRA configuration
        # ----------------------------------------------------------------
        lora_config = LoraConfig(
            r=self.config.lora_r,
            lora_alpha=self.config.lora_alpha,
            lora_dropout=self.config.lora_dropout,
            bias=self.config.lora_bias,
            task_type=TaskType.CAUSAL_LM,
            target_modules=self.config.lora_target_modules,
            inference_mode=False,
        )

        self.peft_model = get_peft_model(self.model, lora_config)

        # Print trainable parameters summary
        trainable_params = sum(
            p.numel() for p in self.peft_model.parameters() if p.requires_grad
        )
        total_params = sum(p.numel() for p in self.peft_model.parameters())
        logger.info(
            f"LoRA applied: {trainable_params:,} trainable params "
            f"({100 * trainable_params / total_params:.2f}% of {total_params:,} total)"
        )
        logger.info(f"LoRA config: r={self.config.lora_r}, alpha={self.config.lora_alpha}, "
                    f"targets={self.config.lora_target_modules}")

        # Enable gradient checkpointing
        if self.config.gradient_checkpointing:
            self.peft_model.enable_input_require_grads()
            logger.info("Gradient checkpointing enabled")

        return self.peft_model, self.tokenizer

    def prepare_dataset(
        self,
        data_path: Optional[str] = None,
        samples: Optional[List[Dict[str, Any]]] = None,
    ) -> Tuple[Any, Any, Any]:
        """
        Load and prepare the training dataset.

        Accepts either a file path to a JSON dataset or a list of samples.
        Formats each sample as an instruction-following prompt.

        Args:
            data_path: Path to JSON file containing training samples
            samples: Direct list of training samples (alternative to data_path)

        Returns:
            Tuple of (train_dataset, eval_dataset, test_dataset)
        """
        try:
            from datasets import Dataset
        except ImportError:
            raise ImportError("datasets library required. Install with: pip install datasets")

        # Load data
        if data_path:
            logger.info(f"Loading dataset from {data_path}")
            with open(data_path, "r") as f:
                raw_samples = json.load(f)
        elif samples:
            raw_samples = samples
        else:
            raise ValueError("Either data_path or samples must be provided")

        if not raw_samples:
            raise ValueError("Empty dataset provided")

        logger.info(f"Preparing {len(raw_samples)} samples for training")

        # Format as instruction prompts — supports both real and legacy formats
        formatted = []
        for sample in raw_samples:
            is_real_format   = "input" in sample and "output" in sample
            is_legacy_format = "clause" in sample and "analysis" in sample
            if not (is_real_format or is_legacy_format):
                logger.warning(f"Skipping malformed sample (unexpected keys: {list(sample.keys())})")
                continue

            # Extract clause_type and risk_level for split stratification
            if is_real_format:
                output = sample["output"]
                clause_type = output.get("clause_type", "OTHER") if isinstance(output, dict) else "OTHER"
                risk_level  = output.get("risk_level",  "LOW")   if isinstance(output, dict) else "LOW"
            else:
                clause_type = sample.get("clause_type", "OTHER")
                risk_level  = sample.get("risk_level",  "LOW")

            formatted.append({
                "text":        format_instruction_sample(sample),
                "clause_type": clause_type,
                "risk_level":  risk_level,
            })

        logger.info(f"Formatted {len(formatted)} valid samples")

        # Split into train/eval/test
        n = len(formatted)
        train_end = int(n * self.config.train_split)
        val_end = train_end + int(n * self.config.val_split)

        random.shuffle(formatted)

        train_data = Dataset.from_list(formatted[:train_end])
        eval_data = Dataset.from_list(formatted[train_end:val_end])
        test_data = Dataset.from_list(formatted[val_end:])

        logger.info(
            f"Dataset splits: train={len(train_data)}, "
            f"eval={len(eval_data)}, test={len(test_data)}"
        )

        return train_data, eval_data, test_data

    def train(
        self,
        train_data: Any,
        eval_data: Any,
        epochs: Optional[int] = None,
        batch_size: Optional[int] = None,
        lr: Optional[float] = None,
    ) -> Any:
        """
        Run supervised fine-tuning using SFTTrainer.

        Args:
            train_data: HuggingFace Dataset for training
            eval_data: HuggingFace Dataset for validation
            epochs: Override number of training epochs
            batch_size: Override per-device batch size
            lr: Override learning rate

        Returns:
            Training results from SFTTrainer
        """
        try:
            from trl import SFTTrainer, SFTConfig
            from transformers import TrainingArguments
        except ImportError:
            raise ImportError("trl library required. Install with: pip install trl")

        if self.peft_model is None or self.tokenizer is None:
            raise RuntimeError("Call setup_model() before training")

        # Apply overrides
        n_epochs = epochs or self.config.num_train_epochs
        bs = batch_size or self.config.per_device_train_batch_size
        learning_rate = lr or self.config.learning_rate

        logger.info(
            f"Starting fine-tuning: epochs={n_epochs}, "
            f"batch_size={bs}, lr={learning_rate}"
        )

        # Create output directory
        Path(self.config.output_dir).mkdir(parents=True, exist_ok=True)

        # Training arguments
        training_args = TrainingArguments(
            output_dir=self.config.output_dir,
            num_train_epochs=n_epochs,
            per_device_train_batch_size=bs,
            per_device_eval_batch_size=self.config.per_device_eval_batch_size,
            gradient_accumulation_steps=self.config.gradient_accumulation_steps,
            optim=self.config.optim,
            save_steps=self.config.save_steps,
            logging_steps=self.config.logging_steps,
            learning_rate=learning_rate,
            weight_decay=self.config.weight_decay,
            fp16=self.config.fp16 and not self.config.bf16,
            bf16=self.config.bf16,
            max_grad_norm=self.config.max_grad_norm,
            warmup_ratio=self.config.warmup_ratio,
            lr_scheduler_type=self.config.lr_scheduler_type,
            group_by_length=True,
            report_to="none",  # Disable wandb/tensorboard by default
            evaluation_strategy="steps",
            eval_steps=self.config.eval_steps,
            load_best_model_at_end=True,
            save_total_limit=2,
        )

        # Initialize SFTTrainer
        trainer = SFTTrainer(
            model=self.peft_model,
            tokenizer=self.tokenizer,
            train_dataset=train_data,
            eval_dataset=eval_data,
            dataset_text_field="text",
            max_seq_length=self.config.max_seq_length,
            args=training_args,
        )

        logger.info("Training started...")
        start_time = time.time()
        train_result = trainer.train()
        elapsed = time.time() - start_time

        logger.info(
            f"Training complete in {elapsed:.1f}s. "
            f"Final loss: {train_result.training_loss:.4f}"
        )

        # Save training metrics
        metrics = train_result.metrics
        trainer.log_metrics("train", metrics)
        trainer.save_metrics("train", metrics)

        return train_result

    def evaluate_model(
        self,
        test_data: Any,
    ) -> Dict[str, float]:
        """
        Evaluate the fine-tuned model on test data.

        Computes:
        - Perplexity: measures language modeling quality
        - Clause classification accuracy: correct clause_type prediction
        - Risk level accuracy: correct risk_level prediction

        Args:
            test_data: HuggingFace Dataset with test samples

        Returns:
            Dictionary of evaluation metrics
        """
        import torch
        import math

        if self.peft_model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded. Call setup_model() first.")

        logger.info(f"Evaluating on {len(test_data)} test samples")

        self.peft_model.eval()
        device = next(self.peft_model.parameters()).device

        # ----------------------------------------------------------------
        # Compute perplexity
        # ----------------------------------------------------------------
        total_loss = 0.0
        total_tokens = 0
        perplexity_samples = min(len(test_data), 50)

        with torch.no_grad():
            for i in range(perplexity_samples):
                sample = test_data[i]
                text = sample["text"]

                inputs = self.tokenizer(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=self.config.max_seq_length,
                ).to(device)

                labels = inputs["input_ids"].clone()
                outputs = self.peft_model(**inputs, labels=labels)

                loss = outputs.loss
                num_tokens = labels.ne(self.tokenizer.pad_token_id).sum().item()
                total_loss += loss.item() * num_tokens
                total_tokens += num_tokens

        perplexity = math.exp(total_loss / max(total_tokens, 1))
        logger.info(f"Perplexity: {perplexity:.2f}")

        # ----------------------------------------------------------------
        # Compute classification accuracy
        # ----------------------------------------------------------------
        clause_correct = 0
        risk_correct = 0
        classification_samples = min(len(test_data), 30)

        valid_clause_types = {
            "LIABILITY", "INDEMNIFICATION", "TERMINATION", "CONFIDENTIALITY",
            "PAYMENT", "INTELLECTUAL_PROPERTY", "DISPUTE_RESOLUTION",
            "GOVERNING_LAW", "FORCE_MAJEURE", "NON_COMPETE", "OTHER",
        }
        valid_risk_levels = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

        for i in range(classification_samples):
            sample = test_data[i]
            clause = sample["text"].split("### Legal Clause:\n")[-1].split("\n\n###")[0].strip()

            # Run inference
            try:
                predicted = self._run_inference(clause)
                pred_data = json.loads(predicted) if predicted else {}

                # Check clause type
                if pred_data.get("clause_type", "").upper() == sample.get("clause_type", "").upper():
                    clause_correct += 1

                # Check risk level
                if pred_data.get("risk_level", "").upper() == sample.get("risk_level", "").upper():
                    risk_correct += 1

            except Exception as e:
                logger.debug(f"Inference failed for sample {i}: {e}")

        clause_accuracy = clause_correct / classification_samples if classification_samples > 0 else 0.0
        risk_accuracy = risk_correct / classification_samples if classification_samples > 0 else 0.0

        metrics = {
            "perplexity": round(perplexity, 2),
            "clause_type_accuracy": round(clause_accuracy, 4),
            "risk_level_accuracy": round(risk_accuracy, 4),
            "eval_samples": len(test_data),
            "perplexity_samples": perplexity_samples,
            "classification_samples": classification_samples,
        }

        logger.info(
            f"Evaluation results: perplexity={perplexity:.2f}, "
            f"clause_accuracy={clause_accuracy:.2%}, "
            f"risk_accuracy={risk_accuracy:.2%}"
        )

        return metrics

    def _run_inference(self, clause_text: str, max_new_tokens: int = 512) -> str:
        """
        Run inference on a single clause using the fine-tuned model.

        Args:
            clause_text: The legal clause to analyze
            max_new_tokens: Maximum tokens to generate

        Returns:
            JSON string with risk analysis
        """
        import torch

        if self.peft_model is None or self.tokenizer is None:
            raise RuntimeError("Model not loaded")

        prompt = INFERENCE_TEMPLATE.format(clause=clause_text)

        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.config.max_seq_length - max_new_tokens,
        ).to(next(self.peft_model.parameters()).device)

        self.peft_model.eval()
        with torch.no_grad():
            output_ids = self.peft_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=0.1,
                do_sample=False,
                pad_token_id=self.tokenizer.eos_token_id,
            )

        # Decode only the new tokens
        new_tokens = output_ids[0][inputs["input_ids"].shape[1]:]
        generated = self.tokenizer.decode(new_tokens, skip_special_tokens=True)

        return generated.strip()

    def save_model(self, path: Optional[str] = None) -> str:
        """
        Save LoRA adapters to disk.

        Only saves the adapter weights, not the full model.
        Use merge_and_save() to get a standalone model.

        Args:
            path: Output directory (defaults to config.output_dir/final_adapter)

        Returns:
            Path where adapters were saved
        """
        if self.peft_model is None:
            raise RuntimeError("No model to save. Call setup_model() first.")

        save_path = path or os.path.join(self.config.output_dir, "final_adapter")
        Path(save_path).mkdir(parents=True, exist_ok=True)

        self.peft_model.save_pretrained(save_path)
        self.tokenizer.save_pretrained(save_path)

        # Save training config
        config_path = os.path.join(save_path, "finetuning_config.json")
        with open(config_path, "w") as f:
            import dataclasses
            json.dump(dataclasses.asdict(self.config), f, indent=2)

        logger.info(f"LoRA adapters saved to: {save_path}")
        return save_path

    def merge_and_save(self, path: Optional[str] = None) -> str:
        """
        Merge LoRA adapters into the base model and save the full model.

        The resulting model can be used for inference without PEFT.
        WARNING: This requires loading the full model and uses significantly more memory.

        Args:
            path: Output directory (defaults to config.output_dir/merged_model)

        Returns:
            Path where merged model was saved
        """
        if self.peft_model is None:
            raise RuntimeError("No model to merge. Call setup_model() first.")

        from peft import PeftModel

        save_path = path or os.path.join(self.config.output_dir, "merged_model")
        Path(save_path).mkdir(parents=True, exist_ok=True)

        logger.info("Merging LoRA adapters into base model (this may take several minutes)...")

        # Merge and unload PEFT
        merged_model = self.peft_model.merge_and_unload()

        # Save full model
        merged_model.save_pretrained(
            save_path,
            safe_serialization=True,  # Save as safetensors
        )
        self.tokenizer.save_pretrained(save_path)

        logger.info(f"Merged model saved to: {save_path}")
        return save_path

    def load_adapter(self, adapter_path: str) -> Tuple[Any, Any]:
        """
        Load a previously saved LoRA adapter.

        Args:
            adapter_path: Path to saved adapter directory

        Returns:
            Tuple of (peft_model, tokenizer)
        """
        from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig
        from peft import PeftModel
        import torch

        logger.info(f"Loading adapter from: {adapter_path}")

        # Load config if available
        config_path = os.path.join(adapter_path, "finetuning_config.json")
        if os.path.exists(config_path):
            with open(config_path) as f:
                saved_config = json.load(f)
            base_model = saved_config.get("base_model", self.config.base_model)
        else:
            base_model = self.config.base_model

        self.tokenizer = AutoTokenizer.from_pretrained(adapter_path)

        bnb_config = None
        if self.config.use_4bit:
            bnb_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.float16,
            )

        base = AutoModelForCausalLM.from_pretrained(
            base_model,
            quantization_config=bnb_config,
            device_map="auto",
            trust_remote_code=True,
        )

        self.peft_model = PeftModel.from_pretrained(base, adapter_path)
        self.peft_model.eval()

        logger.info("Adapter loaded successfully")
        return self.peft_model, self.tokenizer

    def analyze_clause(self, clause_text: str) -> Dict[str, Any]:
        """
        Analyze a single legal clause using the fine-tuned model.

        Args:
            clause_text: The legal clause text to analyze

        Returns:
            Parsed risk analysis dictionary
        """
        raw_output = self._run_inference(clause_text)

        try:
            # Try to parse JSON from output
            json_match = __import__("re").search(r"\{[\s\S]*\}", raw_output)
            if json_match:
                return json.loads(json_match.group(0))
        except (json.JSONDecodeError, AttributeError):
            pass

        # Return raw output wrapped in dict if JSON parsing fails
        return {
            "raw_output": raw_output,
            "clause_type": "OTHER",
            "risk_level": "LOW",
            "explanation": raw_output,
            "suggested_fix": "Manual review required",
            "confidence_score": 0.3,
        }


# ---------------------------------------------------------------------------
# Main demo function
# ---------------------------------------------------------------------------

def main():
    """
    Run the complete fine-tuning pipeline.

    Dataset priority:
      1. Real dataset produced by build_dataset.py
         (looks for dataset/processed/train.json relative to this file)
      2. Falls back to synthetic data if no real dataset is found.

    This function:
    1. Loads / generates the training dataset
    2. Initializes the fine-tuner with a small/fast model for demo
    3. Sets up the model with LoRA
    4. Prepares and splits the dataset
    5. Runs training
    6. Evaluates the model
    7. Saves the adapters
    """
    import torch

    print("=" * 60)
    print("Legal Contract Risk Analyzer - Fine-tuning Pipeline")
    print("=" * 60)

    # Use a small model for demo (replace with Mistral-7B for production)
    DEMO_MODEL = "microsoft/phi-2"  # Smaller model for quick demo
    PRODUCTION_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

    # Detect if we have GPU with enough memory for the larger model
    use_large_model = (
        torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).total_memory > 16e9
    )

    base_model = PRODUCTION_MODEL if use_large_model else DEMO_MODEL

    print(f"\nUsing model: {base_model}")
    print(f"GPU available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"VRAM: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

    # ----------------------------------------------------------------
    # Step 1: Load real dataset or fall back to synthetic
    # ----------------------------------------------------------------
    # Canonical paths written by build_dataset.py
    script_dir   = Path(__file__).parent
    real_train   = script_dir / "dataset" / "processed" / "train.json"
    real_full    = script_dir / "dataset" / "processed" / "legal_clauses_dataset.json"

    dataset_path: str

    if real_train.exists():
        dataset_path = str(real_train)
        print(f"\n[1/6] Loading real dataset from {dataset_path}")
        with open(dataset_path) as f:
            samples = json.load(f)
        print(f"     Loaded {len(samples)} training samples from CUAD contracts")
    elif real_full.exists():
        # Full dataset present but not yet split — use it directly
        dataset_path = str(real_full)
        print(f"\n[1/6] Loading real dataset from {dataset_path}")
        with open(dataset_path) as f:
            samples = json.load(f)
        print(f"     Loaded {len(samples)} samples from CUAD contracts")
    else:
        print(
            "\n[1/6] Real dataset not found at dataset/processed/. "
            "Run build_dataset.py first to generate it.\n"
            "      Falling back to synthetic dataset for demo…"
        )
        samples = create_synthetic_dataset(num_samples=100)
        dataset_path = "/tmp/legal_finetune_data.json"
        with open(dataset_path, "w") as f:
            json.dump(samples, f, indent=2)
        print(f"     Generated {len(samples)} synthetic samples → {dataset_path}")

    # ----------------------------------------------------------------
    # Step 2: Initialize fine-tuner
    # ----------------------------------------------------------------
    print("\n[2/6] Initializing fine-tuner...")
    config = FineTuningConfig(
        base_model=base_model,
        output_dir="./legal_model_demo",
        use_4bit=torch.cuda.is_available(),
        lora_r=8,               # Smaller for demo
        lora_alpha=16,
        num_train_epochs=1,     # 1 epoch for demo
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        learning_rate=2e-4,
        save_steps=100,
        logging_steps=5,
        eval_steps=50,
        max_seq_length=512,     # Shorter for demo
    )

    finetuner = LegalContractFineTuner(config=config)
    print(f"     Fine-tuner initialized: model={base_model}")

    # ----------------------------------------------------------------
    # Step 3: Set up model with LoRA
    # ----------------------------------------------------------------
    print("\n[3/6] Setting up model with LoRA adapters...")
    try:
        model, tokenizer = finetuner.setup_model()
        print(f"     Model ready with LoRA adapters")
    except Exception as e:
        print(f"     Model setup failed: {e}")
        print("     (This is expected if running without GPU or large models)")
        print("\nDemo completed (model loading skipped).")
        print("\nTo run full fine-tuning:")
        print(f"  1. Ensure you have a GPU with >= 16GB VRAM")
        print(f"  2. Set base_model = '{PRODUCTION_MODEL}'")
        print(f"  3. Run: python finetuning.py")
        return

    # ----------------------------------------------------------------
    # Step 4: Prepare dataset
    # ----------------------------------------------------------------
    print("\n[4/6] Preparing dataset splits...")
    train_data, eval_data, test_data = finetuner.prepare_dataset(data_path=dataset_path)
    print(f"     Train: {len(train_data)}, Eval: {len(eval_data)}, Test: {len(test_data)}")

    # ----------------------------------------------------------------
    # Step 5: Train
    # ----------------------------------------------------------------
    print("\n[5/6] Starting fine-tuning...")
    try:
        train_result = finetuner.train(train_data, eval_data)
        print(f"     Training complete. Loss: {train_result.training_loss:.4f}")
    except Exception as e:
        print(f"     Training failed: {e}")
        return

    # ----------------------------------------------------------------
    # Step 6: Evaluate
    # ----------------------------------------------------------------
    print("\n[6/6] Evaluating fine-tuned model...")
    try:
        metrics = finetuner.evaluate_model(test_data)
        print(f"     Perplexity:           {metrics['perplexity']:.2f}")
        print(f"     Clause Type Accuracy: {metrics['clause_type_accuracy']:.2%}")
        print(f"     Risk Level Accuracy:  {metrics['risk_level_accuracy']:.2%}")
    except Exception as e:
        print(f"     Evaluation failed: {e}")

    # ----------------------------------------------------------------
    # Save adapters
    # ----------------------------------------------------------------
    print("\nSaving LoRA adapters...")
    try:
        adapter_path = finetuner.save_model()
        print(f"     Adapters saved to: {adapter_path}")
    except Exception as e:
        print(f"     Save failed: {e}")

    # ----------------------------------------------------------------
    # Demo inference
    # ----------------------------------------------------------------
    print("\nDemo inference on a sample clause:")
    test_clause = (
        "Vendor shall have no liability whatsoever for any damages arising from "
        "this agreement, including direct, indirect, consequential, or punitive damages."
    )
    print(f"\nClause: '{test_clause[:80]}...'")

    try:
        result = finetuner.analyze_clause(test_clause)
        print(f"Predicted clause_type: {result.get('clause_type', 'N/A')}")
        print(f"Predicted risk_level:  {result.get('risk_level', 'N/A')}")
        print(f"Confidence score:      {result.get('confidence_score', 'N/A')}")
    except Exception as e:
        print(f"Inference failed: {e}")

    print("\n" + "=" * 60)
    print("Fine-tuning demo complete!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"  - Use adapter_path in config.py: FINETUNED_MODEL_PATH='{adapter_path}'")
    print(f"  - Set USE_FINETUNED_MODEL=True to enable the fine-tuned model")
    print(f"  - Run merge_and_save() to get a standalone inference model")


if __name__ == "__main__":
    main()
