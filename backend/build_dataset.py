"""
Dataset Builder for Legal Contract Risk Analyzer Fine-Tuning.

Processes raw CUAD .txt contract files into a structured fine-tuning dataset:
  1.  Load all .txt files from a directory
  2.  Clean text (remove headers/footers, page numbers, placeholders)
  3.  Segment into sections (numbered / uppercase headings)
  4.  Extract clauses (paragraphs, sub-items, sentence boundaries)
  5.  Filter noise (special chars, short clauses, sig blocks)
  6.  Deduplicate BEFORE labeling (saves API cost)
  7.  Hash-based cache — skip clauses already labeled in prior runs
  8.  Label via OpenAI API with parallel workers + exponential backoff + timeout
  9.  Validate output (schema, required fields, confidence threshold)
  10. Balance clause types (cap OTHER at 30%)
  11. Format as fine-tuning samples
  12. Export review samples + quality distribution report
  13. Split into train / val / test

Usage:
    python build_dataset.py --input_dir ./dataset --output_dir ./dataset/processed
    python build_dataset.py --max_files 10 --use_llm          # dry-run (no API)

Requirements:
    pip install openai rapidfuzz tqdm python-dotenv
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from openai import OpenAI, RateLimitError, APIError
from rapidfuzz import fuzz
from tqdm import tqdm

load_dotenv()

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------

logging.basicConfig(
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    level=logging.INFO,
)
logger = logging.getLogger("build_dataset")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

MIN_CLAUSE_WORDS    = 40           # discard clauses shorter than this
MAX_CLAUSE_WORDS    = 200          # truncate very long clauses (sentence-aware)
DEDUP_THRESHOLD     = 90           # rapidfuzz similarity threshold (0-100)
CONFIDENCE_MIN      = 0.60         # discard LLM outputs below this confidence
API_RETRY_LIMIT     = 3            # retries per clause on API failure
API_RETRY_BASE_DELAY = 2           # base seconds for exponential backoff
API_TIMEOUT         = 30           # seconds before API call is abandoned
CHECKPOINT_EVERY    = 50           # save checkpoint every N files
EARLY_STOP_LIMIT    = 2000         # stop labeling after this many accepted samples
MAX_SPECIAL_CHAR_RATIO = 0.25      # filter clauses where >25% chars are non-alphanumeric
OTHER_CAP_RATIO     = 0.30         # cap OTHER clause type at 30% of total
REVIEW_SAMPLE_COUNT = 20           # how many samples to export for manual review
API_WORKERS         = 4            # parallel threads for OpenAI calls

VALID_CLAUSE_TYPES = {
    "LIABILITY", "INDEMNIFICATION", "TERMINATION", "CONFIDENTIALITY",
    "PAYMENT", "INTELLECTUAL_PROPERTY", "DISPUTE_RESOLUTION",
    "NON_COMPETE", "OTHER",
}
VALID_RISK_LEVELS = {"LOW", "MEDIUM", "HIGH", "CRITICAL"}

# Patterns that indicate irrelevant text (addresses, sig blocks, notices)
IGNORE_PATTERNS = re.compile(
    r"""(
        \b(facsimile|fax|telephone|tel|e-mail|email|address|zip\s*code|state\s*of|
           city\s*of|county\s*of|notary\s*public|sworn\s*to|
           IN\s+WITNESS\s+WHEREOF|SIGNATURE\s+PAGE|
           \/s\/|__+|signed\s+by|executed\s+by|
           Exhibit\s+[A-Z]|Schedule\s+[A-Z0-9]|Annex\s+[A-Z])\b
    )""",
    re.VERBOSE | re.IGNORECASE,
)

# ---------------------------------------------------------------------------
# Step 1 & 2 — Load and clean
# ---------------------------------------------------------------------------

def load_file(path: Path) -> str:
    """Read a .txt file, trying UTF-8 then latin-1."""
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        return path.read_text(encoding="latin-1")


def clean_text(raw: str) -> str:
    """Remove noise and normalize whitespace."""
    text = re.sub(r"Source:[^\n]*\n?", "", raw)
    text = re.sub(r"(?m)^\s*\d{1,3}\s*$", "", text)
    text = re.sub(r"\[\s*\*+(\s*\*+)*\s*\]", "", text)
    text = re.sub(r"(?im)^\s*exhibit\s+[a-z0-9\-]+\s*$", "", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[\u00a0\u2002-\u200b\u202f\u205f\u3000]+", " ", text)
    text = "\n".join(line.rstrip() for line in text.splitlines())
    return text.strip()


# ---------------------------------------------------------------------------
# Step 3 — Section segmentation
# ---------------------------------------------------------------------------

def segment_sections(text: str) -> list[dict[str, str]]:
    """Split the document into {title, content} sections."""
    lines = text.splitlines()
    sections: list[dict[str, str]] = []
    current_title = "PREAMBLE"
    current_lines: list[str] = []

    for line in lines:
        num_match   = re.match(r"^(\d+(?:\.\d+)*)[.)]\s+([A-Z][^\n]{0,80})$", line.strip())
        upper_match = re.match(r"^([A-Z][A-Z\s/\-]{4,60})$", line.strip())

        if num_match or upper_match:
            content = "\n".join(current_lines).strip()
            if content:
                sections.append({"title": current_title, "content": content})
            current_title = (num_match or upper_match).group(0).strip()
            current_lines = []
        else:
            current_lines.append(line)

    content = "\n".join(current_lines).strip()
    if content:
        sections.append({"title": current_title, "content": content})

    return sections if sections else [{"title": "FULL_DOCUMENT", "content": text}]


# ---------------------------------------------------------------------------
# Step 4 & 5 — Clause extraction with metadata + noise filters
# ---------------------------------------------------------------------------

def _split_paragraphs(text: str) -> list[str]:
    """Split on blank lines, then also on sub-item markers."""
    paragraphs = re.split(r"\n{2,}", text)
    result: list[str] = []
    for para in paragraphs:
        parts = re.split(r"(?=^\s*\([a-z]{1,4}\)\s)", para, flags=re.MULTILINE)
        result.extend(p.strip() for p in parts if p.strip())
    return result


def _word_count(text: str) -> int:
    return len(text.split())


def _is_irrelevant(text: str) -> bool:
    """Return True if the clause is a signature block, address, etc."""
    return bool(IGNORE_PATTERNS.search(text))


def _has_too_many_special_chars(text: str) -> bool:
    """Return True if non-alphanumeric characters exceed MAX_SPECIAL_CHAR_RATIO."""
    if not text:
        return True
    non_alnum = sum(1 for c in text if not c.isalnum() and not c.isspace())
    return (non_alnum / len(text)) > MAX_SPECIAL_CHAR_RATIO


def _truncate_at_sentence(text: str, max_words: int) -> str:
    """
    Truncate to at most max_words, preferring a sentence boundary.
    Falls back to hard cut if no sentence boundary found in last 20% of words.
    """
    words = text.split()
    if len(words) <= max_words:
        return text

    # Rejoin the first max_words words
    candidate = " ".join(words[:max_words])

    # Find the last sentence-ending punctuation in the candidate
    match = None
    for m in re.finditer(r"[.!?](?=\s|$)", candidate):
        match = m

    if match:
        return candidate[: match.end()].strip()

    # No sentence boundary — hard cut with ellipsis
    return candidate + " [...]"


def extract_clauses(sections: list[dict[str, str]], source_file: str) -> list[dict[str, Any]]:
    """
    Extract individual clauses from segmented sections.

    Returns list of dicts with keys:
        clause_text, section, source_file, clause_index
    """
    clauses: list[dict[str, Any]] = []
    clause_index = 0

    for section in sections:
        section_title = section["title"]
        paragraphs = _split_paragraphs(section["content"])

        for para in paragraphs:
            clause = re.sub(r"\s+", " ", para).strip()

            if _word_count(clause) < MIN_CLAUSE_WORDS:
                continue
            if _is_irrelevant(clause):
                continue
            if _has_too_many_special_chars(clause):
                continue

            # Sentence-aware truncation
            clause = _truncate_at_sentence(clause, MAX_CLAUSE_WORDS)

            clauses.append({
                "clause_text":  clause,
                "section":      section_title,
                "source_file":  source_file,
                "clause_index": clause_index,
            })
            clause_index += 1

    return clauses


# ---------------------------------------------------------------------------
# Step 6 — Deduplication BEFORE labeling (saves API cost)
# ---------------------------------------------------------------------------

def deduplicate_clauses(
    clauses: list[dict[str, Any]],
    seen_texts: list[str],
    threshold: int = DEDUP_THRESHOLD,
) -> list[dict[str, Any]]:
    """
    Remove near-duplicate clauses from a candidate list against already-seen texts.
    Mutates seen_texts in-place so duplicates accumulate across files.
    """
    kept: list[dict[str, Any]] = []
    for clause in clauses:
        text = clause["clause_text"]
        is_dup = any(fuzz.token_sort_ratio(text, seen) >= threshold for seen in seen_texts)
        if not is_dup:
            kept.append(clause)
            seen_texts.append(text)
    return kept


# ---------------------------------------------------------------------------
# Step 7 — Hash-based clause cache (persisted to disk)
# ---------------------------------------------------------------------------

def _clause_hash(clause_text: str) -> str:
    return hashlib.sha256(clause_text.strip().encode()).hexdigest()


def load_cache(output_dir: Path) -> dict[str, Any]:
    cache_path = output_dir / "_label_cache.json"
    if cache_path.exists():
        data = json.loads(cache_path.read_text())
        logger.info("Loaded label cache: %d entries", len(data))
        return data
    return {}


def save_cache(output_dir: Path, cache: dict[str, Any]) -> None:
    (output_dir / "_label_cache.json").write_text(json.dumps(cache, indent=2))


# ---------------------------------------------------------------------------
# Step 8 — LLM labeling via OpenAI API
# ---------------------------------------------------------------------------

LABEL_SYSTEM_PROMPT = """\
You are a senior commercial litigation attorney with 20+ years of experience reviewing high-stakes contracts. \
Your task is to classify and assess the risk of a single legal clause with precision and decisiveness.

─── CLAUSE TYPE — choose exactly one ───────────────────────────────────────────
  LIABILITY            — caps, exclusions, or expansions of financial liability
  INDEMNIFICATION      — obligations to defend, indemnify, or hold harmless
  TERMINATION          — rights or conditions to end the agreement
  CONFIDENTIALITY      — non-disclosure, data protection, information handling
  PAYMENT              — fees, invoicing, interest, auto-renewal, price escalation
  INTELLECTUAL_PROPERTY — ownership, assignment, licensing of IP or work product
  DISPUTE_RESOLUTION   — arbitration, jurisdiction, governing law, jury waiver
  NON_COMPETE          — restrictions on competition, solicitation, or hiring
  OTHER                — ONLY if the clause genuinely fits none of the above

CLASSIFICATION RULE: Never default to OTHER out of uncertainty. In ambiguous cases, \
assign the category that best reflects the clause's primary legal function. \
OTHER must be rare and clearly justified.

─── RISK LEVEL — assign based on real legal exposure ───────────────────────────
  CRITICAL  — Severe, unbounded, or one-sided risk. Examples: unlimited liability,
              unilateral indemnification with no carve-outs, no termination rights,
              automatic IP assignment including pre-existing work, perpetual NDAs
              with no exceptions, non-competes that are worldwide or >2 years.

  HIGH      — Significant legal imbalance or substantial exposure. Examples:
              one-sided obligations, overly broad indemnification, short payment
              windows with aggressive interest, narrow termination rights, IP
              ownership disputes, mandatory arbitration in inconvenient venues.

  MEDIUM    — Moderate risk that is addressable with targeted redlines. Examples:
              slightly one-sided but not extreme terms, standard clauses with
              missing carve-outs, auto-renewal with reasonable but improvable notice.

  LOW       — Balanced, standard, and commercially reasonable. Examples: mutual
              indemnity limited to gross negligence, Net 30-45 payment terms,
              90-day termination notice with data return, narrow NDAs with
              standard exceptions.

RISK RULE: Do NOT default to MEDIUM. Assign HIGH or CRITICAL whenever you detect
clear legal imbalance, one-sided obligations, or significant financial/legal exposure.
Justify every CRITICAL or HIGH assignment with specific clause language.

─── OUTPUT FORMAT ───────────────────────────────────────────────────────────────
Respond ONLY with a valid JSON object — no markdown, no prose, no commentary:
{
  "clause_type": "<LIABILITY | INDEMNIFICATION | TERMINATION | CONFIDENTIALITY | PAYMENT | INTELLECTUAL_PROPERTY | DISPUTE_RESOLUTION | NON_COMPETE | OTHER>",
  "risk_level": "<CRITICAL | HIGH | MEDIUM | LOW>",
  "explanation": "<3-5 sentences: identify the specific risk, cite the problematic language, explain the legal consequence for the disadvantaged party>",
  "suggested_fix": "<concrete redline: propose specific replacement language or additions that rebalance the clause; 'No changes needed' only for LOW>",
  "confidence_score": <float 0.0–1.0, reflecting certainty in your classification>
}

GROUNDING RULE: Base every decision solely on the clause text provided. Do not infer \
terms not present. Do not generalize. Be specific, decisive, and legally precise."""

LABEL_USER_PROMPT = """\
Analyze the following legal clause. Classify its type and assess its risk level \
based on the legal exposure it creates for the disadvantaged party. \
Be decisive — do not default to OTHER or MEDIUM without clear justification.

CLAUSE:
{clause_text}

Return only the JSON object."""


def label_clause(client: OpenAI, clause_text: str) -> dict[str, Any] | None:
    """
    Call OpenAI API to label a single clause.
    - Exponential backoff on rate limits
    - Hard timeout per call
    Returns parsed dict or None on failure.
    """
    for attempt in range(1, API_RETRY_LIMIT + 1):
        try:
            response = client.chat.completions.create(
                model="gpt-4o-mini",
                max_tokens=512,
                messages=[
                    {"role": "system", "content": LABEL_SYSTEM_PROMPT},
                    {"role": "user", "content": LABEL_USER_PROMPT.format(clause_text=clause_text)},
                ],
                temperature=0.0,
                timeout=API_TIMEOUT,
            )
            raw = response.choices[0].message.content.strip()
            raw = re.sub(r"^```(?:json)?\s*", "", raw)
            raw = re.sub(r"\s*```$", "", raw)
            return json.loads(raw)

        except json.JSONDecodeError as e:
            logger.warning("JSON parse error on attempt %d: %s", attempt, e)

        except RateLimitError:
            wait = API_RETRY_BASE_DELAY * (2 ** (attempt - 1))   # exponential backoff
            logger.warning("Rate limit hit — waiting %ds (attempt %d)", wait, attempt)
            time.sleep(wait)

        except APIError as e:
            wait = API_RETRY_BASE_DELAY * (2 ** (attempt - 1))
            logger.warning("API error on attempt %d: %s", attempt, e)
            if attempt < API_RETRY_LIMIT:
                time.sleep(wait)

        except Exception as e:
            logger.warning("Unexpected error on attempt %d: %s", attempt, e)
            if attempt < API_RETRY_LIMIT:
                time.sleep(API_RETRY_BASE_DELAY)

    return None


def label_clause_cached(
    client: OpenAI,
    clause: dict[str, Any],
    cache: dict[str, Any],
    stats: dict[str, int],
) -> dict[str, Any] | None:
    """Label a clause, using the hash cache to skip already-seen clauses."""
    h = _clause_hash(clause["clause_text"])
    if h in cache:
        stats["cache_hits"] += 1
        return cache[h]

    label = label_clause(client, clause["clause_text"])
    stats["api_calls"] += 1
    if label is not None:
        cache[h] = label
    return label


# ---------------------------------------------------------------------------
# Step 9 — Validation
# ---------------------------------------------------------------------------

def validate_label(label: dict[str, Any]) -> tuple[bool, list[str]]:
    """Validate a label dict. Returns (is_valid, list_of_errors)."""
    errors: list[str] = []

    for field in ("clause_type", "risk_level", "explanation", "suggested_fix", "confidence_score"):
        if field not in label:
            errors.append(f"Missing field: {field}")

    if "clause_type" in label and label["clause_type"] not in VALID_CLAUSE_TYPES:
        errors.append(f"Invalid clause_type: {label['clause_type']}")

    if "risk_level" in label and label["risk_level"] not in VALID_RISK_LEVELS:
        errors.append(f"Invalid risk_level: {label['risk_level']}")

    if "confidence_score" in label:
        try:
            score = float(label["confidence_score"])
            if not (0.0 <= score <= 1.0):
                errors.append(f"confidence_score out of range: {score}")
            if score < CONFIDENCE_MIN:
                errors.append(f"confidence_score below threshold: {score:.2f} < {CONFIDENCE_MIN}")
        except (TypeError, ValueError):
            errors.append("confidence_score is not a number")

    if "explanation" in label and len(str(label.get("explanation", "")).split()) < 5:
        errors.append("explanation too short")

    return len(errors) == 0, errors


# ---------------------------------------------------------------------------
# Step 10 — Clause type balance guard
# ---------------------------------------------------------------------------

def _other_cap_reached(samples: list[dict[str, Any]]) -> bool:
    """Return True if OTHER clause type already exceeds OTHER_CAP_RATIO of all samples."""
    if not samples:
        return False
    other_count = sum(1 for s in samples if s["output"]["clause_type"] == "OTHER")
    return (other_count / len(samples)) >= OTHER_CAP_RATIO


# ---------------------------------------------------------------------------
# Step 11 — Format as fine-tuning sample
# ---------------------------------------------------------------------------

def format_sample(clause: dict[str, Any], label: dict[str, Any]) -> dict[str, Any]:
    return {
        "input": f"Analyze this clause: {clause['clause_text']}",
        "output": {
            "clause_type":      label["clause_type"],
            "risk_level":       label["risk_level"],
            "explanation":      label["explanation"],
            "suggested_fix":    label["suggested_fix"],
            "confidence_score": float(label["confidence_score"]),
        },
        "metadata": {
            "section":      clause["section"],
            "source_file":  clause["source_file"],
            "clause_index": clause["clause_index"],
        },
    }


# ---------------------------------------------------------------------------
# Step 12 — Quality checks & manual review export
# ---------------------------------------------------------------------------

def export_review_samples(samples: list[dict[str, Any]], output_dir: Path) -> None:
    """Export REVIEW_SAMPLE_COUNT diverse samples for manual inspection."""
    review = samples[:REVIEW_SAMPLE_COUNT]
    path = output_dir / "review_samples.json"
    path.write_text(json.dumps(review, indent=2), encoding="utf-8")
    logger.info("Exported %d review samples → %s", len(review), path)


def log_quality_distribution(samples: list[dict[str, Any]], output_dir: Path) -> None:
    """Log and save risk level + clause type distribution."""
    risk_dist   = Counter(s["output"]["risk_level"]   for s in samples)
    type_dist   = Counter(s["output"]["clause_type"]  for s in samples)
    total = len(samples)

    logger.info("\n=== Dataset Quality Distribution ===")
    logger.info("Risk levels:")
    for level in ["CRITICAL", "HIGH", "MEDIUM", "LOW"]:
        count = risk_dist.get(level, 0)
        logger.info("  %-10s %4d  (%.1f%%)", level, count, 100 * count / total if total else 0)

    logger.info("Clause types:")
    for ctype, count in type_dist.most_common():
        logger.info("  %-30s %4d  (%.1f%%)", ctype, count, 100 * count / total if total else 0)

    dist_path = output_dir / "quality_distribution.json"
    dist_path.write_text(json.dumps({
        "total_samples": total,
        "risk_levels":   dict(risk_dist),
        "clause_types":  dict(type_dist),
    }, indent=2), encoding="utf-8")
    logger.info("Distribution saved → %s", dist_path)


# ---------------------------------------------------------------------------
# Checkpoint helpers
# ---------------------------------------------------------------------------

def _checkpoint_path(output_dir: Path) -> Path:
    return output_dir / "_checkpoint.json"


def load_checkpoint(output_dir: Path) -> dict[str, Any]:
    cp = _checkpoint_path(output_dir)
    if cp.exists():
        data = json.loads(cp.read_text())
        logger.info(
            "Resuming from checkpoint: %d files processed, %d samples so far",
            len(data.get("processed_files", [])), len(data.get("samples", [])),
        )
        return data
    return {"processed_files": [], "samples": [], "seen_clause_texts": []}


def save_checkpoint(output_dir: Path, state: dict[str, Any]) -> None:
    _checkpoint_path(output_dir).write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------------------
# Train / Val / Test split
# ---------------------------------------------------------------------------

def split_dataset(
    samples: list[dict[str, Any]],
    train: float = 0.85,
    val: float = 0.10,
) -> tuple[list, list, list]:
    import random
    random.seed(42)
    shuffled = samples.copy()
    random.shuffle(shuffled)
    n       = len(shuffled)
    n_train = int(n * train)
    n_val   = int(n * val)
    return shuffled[:n_train], shuffled[n_train:n_train + n_val], shuffled[n_train + n_val:]


# ---------------------------------------------------------------------------
# Main pipeline
# ---------------------------------------------------------------------------

def build_dataset(
    input_dir: str,
    output_dir: str,
    api_key: str | None = None,
    max_files: int | None = None,
    max_clauses_per_file: int = 5,
    use_llm: bool = True,
) -> None:
    import random

    input_path  = Path(input_dir)
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    # OpenAI client (only needed when use_llm=True)
    client: OpenAI | None = None
    if use_llm:
        key = api_key or os.environ.get("OPENAI_API_KEY")
        if not key:
            raise ValueError("OPENAI_API_KEY not set. Pass --api_key or set the environment variable.")
        client = OpenAI(api_key=key)
        logger.info("OpenAI client ready (model=gpt-4o-mini, workers=%d)", API_WORKERS)
    else:
        logger.info("--use_llm not set: API calls disabled, will extract and dedup only")

    # Collect all .txt files
    all_files = sorted(input_path.glob("*.txt"))
    if max_files:
        all_files = all_files[:max_files]
    logger.info("Found %d .txt files in %s", len(all_files), input_path)

    # Load checkpoint + cache
    checkpoint = load_checkpoint(output_path)
    processed_files: set[str]     = set(checkpoint["processed_files"])
    samples: list[dict[str, Any]] = checkpoint["samples"]
    seen_clause_texts: list[str]  = checkpoint.get("seen_clause_texts", [])
    cache: dict[str, Any]         = load_cache(output_path) if use_llm else {}

    # Stats
    stats: dict[str, int] = {
        "files_total":        len(all_files),
        "files_processed":    len(processed_files),
        "clauses_extracted":  0,
        "clauses_after_dedup": 0,
        "clauses_labeled":    0,
        "clauses_rejected":   0,
        "api_calls":          0,
        "cache_hits":         0,
        "api_errors":         0,
        "other_skipped":      0,
        "early_stopped":      0,
    }

    files_since_checkpoint = 0
    all_extracted_clauses: list[dict[str, Any]] = []  # saved before labeling for debugging
    early_stopped = False

    for txt_file in tqdm(all_files, desc="Processing contracts", unit="file"):
        if txt_file.name in processed_files:
            continue

        if early_stopped:
            break

        # --- Load & clean ---
        raw  = load_file(txt_file)
        text = clean_text(raw)

        # --- Segment ---
        sections = segment_sections(text)

        # --- Extract clauses ---
        clauses = extract_clauses(sections, txt_file.name)
        stats["clauses_extracted"] += len(clauses)

        # Cap clauses per file
        if len(clauses) > max_clauses_per_file:
            random.seed(hash(txt_file.name))
            clauses = random.sample(clauses, max_clauses_per_file)

        # --- Deduplicate BEFORE labeling ---
        clauses = deduplicate_clauses(clauses, seen_clause_texts)
        stats["clauses_after_dedup"] += len(clauses)

        all_extracted_clauses.extend(clauses)

        if not use_llm:
            processed_files.add(txt_file.name)
            stats["files_processed"] += 1
            continue

        # --- Parallel LLM labeling ---
        def _label_one(clause: dict[str, Any]) -> tuple[dict[str, Any], dict[str, Any] | None]:
            label = label_clause_cached(client, clause, cache, stats)
            return clause, label

        with ThreadPoolExecutor(max_workers=API_WORKERS) as executor:
            futures = {executor.submit(_label_one, c): c for c in clauses}

            for future in as_completed(futures):
                if len(samples) >= EARLY_STOP_LIMIT:
                    early_stopped = True
                    stats["early_stopped"] = 1
                    logger.info("Early stop: reached %d labeled samples", EARLY_STOP_LIMIT)
                    executor.shutdown(wait=False, cancel_futures=True)
                    break

                clause, label = future.result()

                if label is None:
                    stats["api_errors"] += 1
                    continue

                valid, errors = validate_label(label)
                if not valid:
                    logger.debug("Rejected clause from %s: %s", txt_file.name, errors)
                    stats["clauses_rejected"] += 1
                    continue

                # Balance guard: skip excess OTHER clauses
                if label["clause_type"] == "OTHER" and _other_cap_reached(samples):
                    stats["other_skipped"] += 1
                    continue

                samples.append(format_sample(clause, label))
                stats["clauses_labeled"] += 1

        # Mark file as done
        processed_files.add(txt_file.name)
        stats["files_processed"] += 1
        files_since_checkpoint += 1

        # Periodic checkpoint + cache flush
        if files_since_checkpoint >= CHECKPOINT_EVERY:
            save_checkpoint(output_path, {
                "processed_files":   list(processed_files),
                "samples":           samples,
                "seen_clause_texts": seen_clause_texts,
            })
            save_cache(output_path, cache)
            logger.info(
                "Checkpoint saved — %d samples | API calls: %d | Cache hits: %d",
                len(samples), stats["api_calls"], stats["cache_hits"],
            )
            files_since_checkpoint = 0

    # Final checkpoint + cache
    save_checkpoint(output_path, {
        "processed_files":   list(processed_files),
        "samples":           samples,
        "seen_clause_texts": seen_clause_texts,
    })
    if use_llm:
        save_cache(output_path, cache)

    # --- Save intermediate extracted clauses (pre-labeling, for debugging) ---
    extracted_path = output_path / "extracted_clauses.json"
    extracted_path.write_text(json.dumps(all_extracted_clauses, indent=2), encoding="utf-8")
    logger.info("Saved %d extracted clauses (pre-label) → %s", len(all_extracted_clauses), extracted_path)

    if not use_llm or not samples:
        logger.info("Extraction complete. %d clauses extracted (LLM disabled — no samples labeled).", len(all_extracted_clauses))
        return

    # --- Split ---
    train_set, val_set, test_set = split_dataset(samples)
    logger.info("Split → train: %d | val: %d | test: %d", len(train_set), len(val_set), len(test_set))

    # --- Write outputs ---
    (output_path / "legal_clauses_dataset.json").write_text(json.dumps(samples, indent=2), encoding="utf-8")
    (output_path / "train.json").write_text(json.dumps(train_set, indent=2), encoding="utf-8")
    (output_path / "val.json").write_text(  json.dumps(val_set,   indent=2), encoding="utf-8")
    (output_path / "test.json").write_text( json.dumps(test_set,  indent=2), encoding="utf-8")

    # --- Quality checks & review ---
    export_review_samples(samples, output_path)
    log_quality_distribution(samples, output_path)

    # --- Stats ---
    stats_path = output_path / "build_stats.json"
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    logger.info(
        "\n=== Dataset Build Complete ===\n"
        "  Files processed  : %d / %d\n"
        "  Clauses extracted: %d\n"
        "  After dedup      : %d\n"
        "  Clauses labeled  : %d\n"
        "  Clauses rejected : %d  (low-confidence / invalid)\n"
        "  OTHER skipped    : %d  (balance cap)\n"
        "  API calls made   : %d\n"
        "  Cache hits       : %d  (saved API calls)\n"
        "  API errors       : %d\n"
        "  Early stopped    : %s\n"
        "  Output dir       : %s",
        stats["files_processed"], stats["files_total"],
        stats["clauses_extracted"],
        stats["clauses_after_dedup"],
        stats["clauses_labeled"],
        stats["clauses_rejected"],
        stats["other_skipped"],
        stats["api_calls"],
        stats["cache_hits"],
        stats["api_errors"],
        "Yes" if stats.get("early_stopped") else "No",
        output_path,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a fine-tuning dataset from CUAD legal contract .txt files.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--input_dir",
        default="./dataset",
        help="Directory containing .txt contract files",
    )
    parser.add_argument(
        "--output_dir",
        default="./dataset/processed",
        help="Directory to write the processed dataset files",
    )
    parser.add_argument(
        "--api_key",
        default=None,
        help="OpenAI API key (or set OPENAI_API_KEY env var / .env file)",
    )
    parser.add_argument(
        "--max_files",
        type=int,
        default=None,
        help="Limit processing to N files (useful for testing)",
    )
    parser.add_argument(
        "--max_clauses_per_file",
        type=int,
        default=5,
        help="Maximum clauses to label per contract file",
    )
    parser.add_argument(
        "--use_llm",
        action="store_true",
        default=False,
        help="Enable LLM labeling via OpenAI API (omit for dry-run extraction only)",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    build_dataset(
        input_dir=args.input_dir,
        output_dir=args.output_dir,
        api_key=args.api_key,
        max_files=args.max_files,
        max_clauses_per_file=args.max_clauses_per_file,
        use_llm=args.use_llm,
    )
