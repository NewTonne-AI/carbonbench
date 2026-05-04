#!/usr/bin/env python3
"""
CarbonBench baseline evaluation script.

Evaluates LLM performance on the CarbonBench benchmark (T1/T2/T3 tasks)
using Claude Sonnet 4.6, GPT-4o, and Gemini 2.5 Pro.

Usage:
    cd backend
    python scripts/evaluate_baseline.py --model claude --limit 10 --dry-run
    python scripts/evaluate_baseline.py --model gpt4o --task T1
    python scripts/evaluate_baseline.py --model gemini
    python scripts/evaluate_baseline.py --model all --limit 50
"""
import argparse
import json
import logging
import os
import re
import string
import sys
import time
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Path setup — load .env from project root
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
CARBONBENCH_DIR = BACKEND_DIR / "carbonbench"
RESULTS_DIR = CARBONBENCH_DIR / "baseline_results"

sys.path.insert(0, str(BACKEND_DIR))

# Load .env before any SDK imports
try:
    from dotenv import load_dotenv

    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass  # dotenv not required if env vars are already set

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("carbonbench-eval")

# ---------------------------------------------------------------------------
# Model configuration
# ---------------------------------------------------------------------------
MODEL_CONFIGS = {
    # ── Frontier tier ──
    "opus": {
        "display_name": "Claude Opus 4.6",
        "model_id": "claude-opus-4-6",
        "provider": "anthropic",
        "tier": "frontier",
        "input_cost_per_1k": 0.015,   # $15 / 1M tokens
        "output_cost_per_1k": 0.075,  # $75 / 1M tokens
    },
    "gpt5": {
        "display_name": "GPT-5.4",
        "model_id": "gpt-5.4",
        "provider": "openai",
        "tier": "frontier",
        "input_cost_per_1k": 0.005,   # $5 / 1M tokens
        "output_cost_per_1k": 0.020,  # $20 / 1M tokens
    },
    "gemini-pro": {
        "display_name": "Gemini 3.1 Pro",
        "model_id": "gemini-3.1-pro-preview",
        "provider": "google",
        "tier": "frontier",
        "input_cost_per_1k": 0.002,   # $2 / 1M tokens
        "output_cost_per_1k": 0.012,  # $12 / 1M tokens
    },
    # ── Mid-tier ──
    "sonnet": {
        "display_name": "Claude Sonnet 4.6",
        "model_id": "claude-sonnet-4-6",
        "provider": "anthropic",
        "tier": "mid",
        "input_cost_per_1k": 0.003,   # $3 / 1M tokens
        "output_cost_per_1k": 0.015,  # $15 / 1M tokens
    },
    "gpt4o": {
        "display_name": "GPT-4o",
        "model_id": "gpt-4o",
        "provider": "openai",
        "tier": "mid",
        "input_cost_per_1k": 0.0025,  # $2.50 / 1M tokens
        "output_cost_per_1k": 0.010,  # $10 / 1M tokens
    },
    "gemini-flash": {
        "display_name": "Gemini 2.5 Flash",
        "model_id": "gemini-2.5-flash",
        "provider": "google",
        "tier": "mid",
        "input_cost_per_1k": 0.0003,  # $0.30 / 1M tokens
        "output_cost_per_1k": 0.0025, # $2.50 / 1M tokens
    },
}

SYSTEM_PROMPT = (
    "You are answering questions about Gold Standard carbon credit projects. "
    "Answer concisely and precisely. Follow these formatting rules:\n"
    "- For Yes/No questions, answer only 'Yes' or 'No'.\n"
    "- For numeric answers, respond with just the number (include units only if asked).\n"
    "- For list answers, respond with a JSON array, e.g. [\"item1\", \"item2\"].\n"
    "- For text answers, be direct and factual. Do not add explanations unless asked.\n"
    "- If the answer is a count, respond with just the integer.\n"
)

# ---------------------------------------------------------------------------
# Scoring functions
# ---------------------------------------------------------------------------


def _normalize(text: str) -> str:
    """Lowercase, strip whitespace, remove punctuation, normalize unicode."""
    text = str(text).lower().strip()
    text = unicodedata.normalize("NFKD", text)
    # Remove punctuation except hyphens within words
    text = re.sub(r"[^\w\s\-]", "", text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def score_exact(predicted: str, gold: str) -> float:
    """Normalized exact match (lowercase, strip, remove punctuation)."""
    return 1.0 if _normalize(predicted) == _normalize(gold) else 0.0


def score_fuzzy_f1(predicted: str, gold: str) -> float:
    """Token-level F1 score."""
    pred_tokens = _normalize(predicted).split()
    gold_tokens = _normalize(gold).split()

    if not gold_tokens:
        return 1.0 if not pred_tokens else 0.0
    if not pred_tokens:
        return 0.0

    common = set(pred_tokens) & set(gold_tokens)
    if not common:
        return 0.0

    # Use multiset intersection for proper counting
    from collections import Counter

    pred_counts = Counter(pred_tokens)
    gold_counts = Counter(gold_tokens)
    common_count = sum((pred_counts & gold_counts).values())

    precision = common_count / len(pred_tokens)
    recall = common_count / len(gold_tokens)

    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)


def _extract_numbers(text: str) -> list[float]:
    """Extract all numeric values from text."""
    text = str(text).replace(",", "")
    # Match integers, decimals, negatives, and scientific notation
    matches = re.findall(r"-?\d+\.?\d*(?:e[+-]?\d+)?", text, re.IGNORECASE)
    result = []
    for m in matches:
        try:
            result.append(float(m))
        except ValueError:
            continue
    return result


def score_numeric(predicted: str, gold: str, tolerance: float = 0.05) -> float:
    """Extract numbers and compare within tolerance.

    Returns 1.0 if the primary number in predicted matches the primary
    number in gold within the given relative tolerance.
    """
    pred_nums = _extract_numbers(predicted)
    gold_nums = _extract_numbers(gold)

    if not gold_nums:
        # Gold has no number — fall back to exact match
        return score_exact(predicted, gold)
    if not pred_nums:
        return 0.0

    gold_val = gold_nums[0]
    pred_val = pred_nums[0]

    # Handle zero case
    if gold_val == 0:
        return 1.0 if pred_val == 0 else 0.0

    relative_error = abs(pred_val - gold_val) / abs(gold_val)
    return 1.0 if relative_error <= tolerance else 0.0


def score_boolean(predicted: str, gold: str) -> float:
    """Yes/No comparison."""
    pred_lower = predicted.strip().lower()
    gold_lower = gold.strip().lower()

    # Normalize common boolean representations
    yes_set = {"yes", "true", "1", "correct", "affirmative"}
    no_set = {"no", "false", "0", "incorrect", "negative"}

    pred_bool = None
    gold_bool = None

    for word in pred_lower.split():
        if word in yes_set:
            pred_bool = True
            break
        if word in no_set:
            pred_bool = False
            break

    for word in gold_lower.split():
        if word in yes_set:
            gold_bool = True
            break
        if word in no_set:
            gold_bool = False
            break

    if pred_bool is None or gold_bool is None:
        return score_exact(predicted, gold)

    return 1.0 if pred_bool == gold_bool else 0.0


def _parse_list(text: str) -> list[str]:
    """Parse a JSON list or comma-separated string into a list of items."""
    text = text.strip()

    # Try JSON parse first
    try:
        parsed = json.loads(text)
        if isinstance(parsed, list):
            return [_normalize(str(item)) for item in parsed]
    except (json.JSONDecodeError, TypeError):
        pass

    # Try JSON array extraction from surrounding text
    match = re.search(r"\[.*?\]", text, re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group())
            if isinstance(parsed, list):
                return [_normalize(str(item)) for item in parsed]
        except (json.JSONDecodeError, TypeError):
            pass

    # Fall back to comma/newline separated
    items = re.split(r"[,\n]", text)
    return [_normalize(item) for item in items if _normalize(item)]


def score_list(predicted: str, gold: str) -> float:
    """Parse lists and compute Jaccard similarity."""
    pred_items = set(_parse_list(predicted))
    gold_items = set(_parse_list(gold))

    if not gold_items:
        return 1.0 if not pred_items else 0.0
    if not pred_items:
        return 0.0

    intersection = pred_items & gold_items
    union = pred_items | gold_items
    return len(intersection) / len(union) if union else 0.0


def compute_score(predicted: str, gold: str, answer_type: str) -> dict[str, float]:
    """Compute all applicable scores for a QA pair.

    Returns a dict with the primary score and all component scores.
    """
    scores: dict[str, float] = {}

    # Always compute these
    scores["exact_match"] = score_exact(predicted, gold)
    scores["fuzzy_f1"] = score_fuzzy_f1(predicted, gold)

    # Type-specific primary scoring
    if answer_type == "boolean":
        scores["boolean"] = score_boolean(predicted, gold)
        scores["primary"] = scores["boolean"]
    elif answer_type == "numeric":
        scores["numeric"] = score_numeric(predicted, gold)
        scores["primary"] = scores["numeric"]
    elif answer_type == "list":
        scores["list_jaccard"] = score_list(predicted, gold)
        scores["primary"] = scores["list_jaccard"]
    elif answer_type == "reasoning":
        # Reasoning answers are open-ended; use fuzzy F1 as primary
        scores["primary"] = scores["fuzzy_f1"]
    else:
        # extractive — use exact match, fall back to fuzzy F1
        scores["primary"] = max(scores["exact_match"], scores["fuzzy_f1"])

    return scores


# ---------------------------------------------------------------------------
# LLM client wrappers
# ---------------------------------------------------------------------------


@dataclass
class LLMResponse:
    text: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    error: Optional[str] = None


def _call_claude(question: str, model_id: str) -> LLMResponse:
    """Call Anthropic Claude API."""
    import anthropic

    client = anthropic.Anthropic()
    t0 = time.monotonic()
    try:
        response = client.messages.create(
            model=model_id,
            max_tokens=512,
            system=SYSTEM_PROMPT,
            messages=[{"role": "user", "content": question}],
        )
        latency = (time.monotonic() - t0) * 1000
        text = response.content[0].text if response.content else ""
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency,
        )
    except anthropic.RateLimitError as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=f"RateLimit: {e}")
    except Exception as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=str(e))


def _call_openai(question: str, model_id: str) -> LLMResponse:
    """Call OpenAI API."""
    import openai

    client = openai.OpenAI()
    t0 = time.monotonic()
    try:
        # GPT-5.x uses max_completion_tokens, older models use max_tokens
        token_param = "max_completion_tokens" if "gpt-5" in model_id else "max_tokens"
        response = client.chat.completions.create(
            model=model_id,
            **{token_param: 512},
            messages=[
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": question},
            ],
        )
        latency = (time.monotonic() - t0) * 1000
        text = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency,
        )
    except openai.RateLimitError as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=f"RateLimit: {e}")
    except Exception as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=str(e))


def _call_gemini(question: str, model_id: str) -> LLMResponse:
    """Call Google Gemini API."""
    import google.generativeai as genai

    genai.configure(api_key=os.environ.get("GOOGLE_API_KEY"))
    model = genai.GenerativeModel(
        model_name=model_id,
        system_instruction=SYSTEM_PROMPT,
    )
    t0 = time.monotonic()
    try:
        response = model.generate_content(
            question,
            generation_config=genai.types.GenerationConfig(max_output_tokens=512),
        )
        latency = (time.monotonic() - t0) * 1000
        text = response.text if response.text else ""
        # Gemini usage metadata
        usage = response.usage_metadata
        input_tokens = usage.prompt_token_count if usage else 0
        output_tokens = usage.candidates_token_count if usage else 0
        return LLMResponse(
            text=text,
            input_tokens=input_tokens,
            output_tokens=output_tokens,
            latency_ms=latency,
        )
    except Exception as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=str(e))


PROVIDER_CALLERS = {
    "anthropic": _call_claude,
    "openai": _call_openai,
    "google": _call_gemini,
}

# ---------------------------------------------------------------------------
# Retry wrapper
# ---------------------------------------------------------------------------

MAX_RETRIES = 3
RETRY_BACKOFF_BASE = 2.0  # seconds


def call_llm_with_retry(question: str, model_key: str) -> LLMResponse:
    """Call LLM with exponential backoff retry on rate limit errors."""
    config = MODEL_CONFIGS[model_key]
    caller = PROVIDER_CALLERS[config["provider"]]
    model_id = config["model_id"]

    for attempt in range(MAX_RETRIES):
        resp = caller(question, model_id)
        if resp.error and "RateLimit" in resp.error:
            wait = RETRY_BACKOFF_BASE * (2 ** attempt)
            logger.warning(
                "Rate limited (attempt %d/%d), waiting %.1fs...",
                attempt + 1,
                MAX_RETRIES,
                wait,
            )
            time.sleep(wait)
            continue
        return resp

    # All retries exhausted
    return resp  # type: ignore[possibly-undefined]


# ---------------------------------------------------------------------------
# Data loading
# ---------------------------------------------------------------------------


def load_test_data(
    path: Path,
    task_filter: Optional[str] = None,
    limit: Optional[int] = None,
) -> list[dict]:
    """Load QA pairs from JSONL, optionally filtered by task and limited."""
    qa_pairs = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if task_filter and item.get("task") != task_filter:
                continue
            qa_pairs.append(item)
            if limit and len(qa_pairs) >= limit:
                break
    return qa_pairs


# ---------------------------------------------------------------------------
# Result aggregation
# ---------------------------------------------------------------------------


@dataclass
class EvalResult:
    """Per-QA evaluation result."""
    qa_id: str
    task: str
    subtask: Optional[str]
    difficulty: str
    answer_type: str
    question: str
    gold_answer: str
    predicted_answer: str
    scores: dict[str, float]
    input_tokens: int
    output_tokens: int
    latency_ms: float
    error: Optional[str] = None


def aggregate_scores(results: list[EvalResult]) -> dict[str, Any]:
    """Aggregate evaluation results by task, subtask, difficulty, answer_type."""

    def _mean(values: list[float]) -> float:
        return sum(values) / len(values) if values else 0.0

    def _agg_group(group: list[EvalResult]) -> dict[str, Any]:
        primary_scores = [r.scores["primary"] for r in group if "primary" in r.scores]
        exact_scores = [r.scores["exact_match"] for r in group if "exact_match" in r.scores]
        f1_scores = [r.scores["fuzzy_f1"] for r in group if "fuzzy_f1" in r.scores]
        errors = [r for r in group if r.error]
        return {
            "count": len(group),
            "primary_score": round(_mean(primary_scores), 4),
            "exact_match": round(_mean(exact_scores), 4),
            "fuzzy_f1": round(_mean(f1_scores), 4),
            "error_count": len(errors),
        }

    # Group by various dimensions
    by_task: dict[str, list[EvalResult]] = defaultdict(list)
    by_subtask: dict[str, list[EvalResult]] = defaultdict(list)
    by_difficulty: dict[str, list[EvalResult]] = defaultdict(list)
    by_answer_type: dict[str, list[EvalResult]] = defaultdict(list)

    for r in results:
        by_task[r.task].append(r)
        if r.subtask:
            by_subtask[r.subtask].append(r)
        by_difficulty[r.difficulty].append(r)
        by_answer_type[r.answer_type].append(r)

    # Compute total cost
    total_input_tokens = sum(r.input_tokens for r in results)
    total_output_tokens = sum(r.output_tokens for r in results)
    total_latency_ms = sum(r.latency_ms for r in results)

    return {
        "overall": _agg_group(results),
        "by_task": {k: _agg_group(v) for k, v in sorted(by_task.items())},
        "by_subtask": {k: _agg_group(v) for k, v in sorted(by_subtask.items())} if by_subtask else {},
        "by_difficulty": {k: _agg_group(v) for k, v in sorted(by_difficulty.items())},
        "by_answer_type": {k: _agg_group(v) for k, v in sorted(by_answer_type.items())},
        "token_usage": {
            "total_input_tokens": total_input_tokens,
            "total_output_tokens": total_output_tokens,
            "avg_latency_ms": round(total_latency_ms / len(results), 1) if results else 0,
        },
    }


def compute_cost(
    total_input_tokens: int,
    total_output_tokens: int,
    model_key: str,
) -> float:
    """Compute estimated cost in USD."""
    config = MODEL_CONFIGS[model_key]
    input_cost = (total_input_tokens / 1000) * config["input_cost_per_1k"]
    output_cost = (total_output_tokens / 1000) * config["output_cost_per_1k"]
    return round(input_cost + output_cost, 4)


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def run_evaluation(
    qa_pairs: list[dict],
    model_key: str,
    dry_run: bool = False,
) -> list[EvalResult]:
    """Run evaluation on all QA pairs for a single model."""
    config = MODEL_CONFIGS[model_key]
    logger.info(
        "Starting evaluation: model=%s (%s), qa_pairs=%d, dry_run=%s",
        config["display_name"],
        config["model_id"],
        len(qa_pairs),
        dry_run,
    )

    results: list[EvalResult] = []

    for i, qa in enumerate(qa_pairs):
        qa_id = qa["id"]
        question = qa["question"]
        gold = qa["answer"]
        answer_type = qa["answer_type"]
        task = qa["task"]
        subtask = qa.get("subtask")
        difficulty = qa["difficulty"]

        if dry_run:
            # In dry-run, simulate with gold answer
            predicted = gold
            resp = LLMResponse(
                text=gold,
                input_tokens=len(question.split()) * 2,  # rough estimate
                output_tokens=len(gold.split()) * 2,
                latency_ms=0.0,
            )
        else:
            resp = call_llm_with_retry(question, model_key)
            predicted = resp.text

        scores = compute_score(predicted, gold, answer_type)

        result = EvalResult(
            qa_id=qa_id,
            task=task,
            subtask=subtask,
            difficulty=difficulty,
            answer_type=answer_type,
            question=question,
            gold_answer=gold,
            predicted_answer=predicted,
            scores=scores,
            input_tokens=resp.input_tokens,
            output_tokens=resp.output_tokens,
            latency_ms=resp.latency_ms,
            error=resp.error,
        )
        results.append(result)

        # Progress logging
        if (i + 1) % 50 == 0 or (i + 1) == len(qa_pairs):
            running_primary = sum(
                r.scores.get("primary", 0) for r in results
            ) / len(results)
            total_in = sum(r.input_tokens for r in results)
            total_out = sum(r.output_tokens for r in results)
            cost = compute_cost(total_in, total_out, model_key)
            logger.info(
                "[%d/%d] primary=%.3f, cost=$%.4f, errors=%d",
                i + 1,
                len(qa_pairs),
                running_primary,
                cost,
                sum(1 for r in results if r.error),
            )

    return results


def save_results(
    results: list[EvalResult],
    model_key: str,
    aggregated: dict[str, Any],
    cost_usd: float,
    args: argparse.Namespace,
) -> Path:
    """Save results to JSON file."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    config = MODEL_CONFIGS[model_key]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    output = {
        "metadata": {
            "model": config["display_name"],
            "model_id": config["model_id"],
            "provider": config["provider"],
            "timestamp": timestamp,
            "total_qa_pairs": len(results),
            "cost_usd": cost_usd,
            "dry_run": args.dry_run,
            "task_filter": args.task,
            "limit": args.limit,
        },
        "aggregated": aggregated,
        "per_qa_results": [
            {
                "id": r.qa_id,
                "task": r.task,
                "subtask": r.subtask,
                "difficulty": r.difficulty,
                "answer_type": r.answer_type,
                "question": r.question,
                "gold_answer": r.gold_answer,
                "predicted_answer": r.predicted_answer,
                "scores": r.scores,
                "input_tokens": r.input_tokens,
                "output_tokens": r.output_tokens,
                "latency_ms": round(r.latency_ms, 1),
                "error": r.error,
            }
            for r in results
        ],
    }

    filename = f"{model_key}.json"
    outpath = RESULTS_DIR / filename
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Results saved to %s", outpath)
    return outpath


def print_summary(model_key: str, aggregated: dict[str, Any], cost_usd: float) -> None:
    """Print a human-readable summary table."""
    config = MODEL_CONFIGS[model_key]
    print("\n" + "=" * 72)
    print(f"  CarbonBench Baseline — {config['display_name']} ({config['model_id']})")
    print("=" * 72)

    overall = aggregated["overall"]
    print(f"\n  Overall ({overall['count']} QA pairs)")
    print(f"    Primary Score:  {overall['primary_score']:.4f}")
    print(f"    Exact Match:    {overall['exact_match']:.4f}")
    print(f"    Fuzzy F1:       {overall['fuzzy_f1']:.4f}")
    print(f"    Errors:         {overall['error_count']}")

    # By task
    print(f"\n  {'Task':<8} {'Count':>6} {'Primary':>9} {'Exact':>9} {'F1':>9}")
    print(f"  {'-'*8} {'-'*6} {'-'*9} {'-'*9} {'-'*9}")
    for task, stats in aggregated["by_task"].items():
        print(
            f"  {task:<8} {stats['count']:>6} "
            f"{stats['primary_score']:>9.4f} "
            f"{stats['exact_match']:>9.4f} "
            f"{stats['fuzzy_f1']:>9.4f}"
        )

    # By subtask (if any)
    if aggregated.get("by_subtask"):
        print(f"\n  {'Subtask':<8} {'Count':>6} {'Primary':>9} {'Exact':>9} {'F1':>9}")
        print(f"  {'-'*8} {'-'*6} {'-'*9} {'-'*9} {'-'*9}")
        for subtask, stats in aggregated["by_subtask"].items():
            print(
                f"  {subtask:<8} {stats['count']:>6} "
                f"{stats['primary_score']:>9.4f} "
                f"{stats['exact_match']:>9.4f} "
                f"{stats['fuzzy_f1']:>9.4f}"
            )

    # By difficulty
    print(f"\n  {'Difficulty':<10} {'Count':>6} {'Primary':>9} {'Exact':>9} {'F1':>9}")
    print(f"  {'-'*10} {'-'*6} {'-'*9} {'-'*9} {'-'*9}")
    for diff, stats in aggregated["by_difficulty"].items():
        print(
            f"  {diff:<10} {stats['count']:>6} "
            f"{stats['primary_score']:>9.4f} "
            f"{stats['exact_match']:>9.4f} "
            f"{stats['fuzzy_f1']:>9.4f}"
        )

    # By answer type
    print(f"\n  {'Answer Type':<12} {'Count':>6} {'Primary':>9} {'Exact':>9} {'F1':>9}")
    print(f"  {'-'*12} {'-'*6} {'-'*9} {'-'*9} {'-'*9}")
    for atype, stats in aggregated["by_answer_type"].items():
        print(
            f"  {atype:<12} {stats['count']:>6} "
            f"{stats['primary_score']:>9.4f} "
            f"{stats['exact_match']:>9.4f} "
            f"{stats['fuzzy_f1']:>9.4f}"
        )

    # Cost
    usage = aggregated["token_usage"]
    print(f"\n  Token Usage")
    print(f"    Input tokens:   {usage['total_input_tokens']:,}")
    print(f"    Output tokens:  {usage['total_output_tokens']:,}")
    print(f"    Avg latency:    {usage['avg_latency_ms']:.0f} ms")
    print(f"    Est. cost:      ${cost_usd:.4f}")
    print("=" * 72 + "\n")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CarbonBench baseline evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/evaluate_baseline.py --model claude --limit 10 --dry-run
  python scripts/evaluate_baseline.py --model gpt4o --task T1
  python scripts/evaluate_baseline.py --model all
        """,
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()) + ["all", "frontier", "mid"],
        default="sonnet",
        help="Model key, 'all' for all 6, 'frontier' for 3 frontier, 'mid' for 3 mid-tier",
    )
    parser.add_argument(
        "--task",
        choices=["T1", "T2", "T3"],
        default=None,
        help="Filter QA pairs by task (default: all tasks)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N QA pairs (default: all)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without making API calls (uses gold answer as prediction)",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=str(CARBONBENCH_DIR / "carbonbench_test.jsonl"),
        help="Path to test JSONL file",
    )
    return parser.parse_args()


def validate_api_keys(model_keys: list[str]) -> bool:
    """Check that required API keys are present."""
    provider_key_map = {
        "anthropic": "ANTHROPIC_API_KEY",
        "openai": "OPENAI_API_KEY",
        "google": "GEMINI_API_KEY",
    }
    key_map = {
        mk: provider_key_map[MODEL_CONFIGS[mk]["provider"]]
        for mk in model_keys
    }
    missing = []
    for mk in model_keys:
        env_var = key_map[mk]
        if not os.environ.get(env_var):
            missing.append(f"{env_var} (for {MODEL_CONFIGS[mk]['display_name']})")
    if missing:
        logger.error("Missing API keys: %s", ", ".join(missing))
        return False
    return True


def main() -> None:
    args = parse_args()

    # Determine which models to run
    if args.model == "all":
        model_keys = list(MODEL_CONFIGS.keys())
    elif args.model == "frontier":
        model_keys = [k for k, v in MODEL_CONFIGS.items() if v.get("tier") == "frontier"]
    elif args.model == "mid":
        model_keys = [k for k, v in MODEL_CONFIGS.items() if v.get("tier") == "mid"]
    else:
        model_keys = [args.model]

    # Validate API keys (skip in dry-run)
    if not args.dry_run:
        if not validate_api_keys(model_keys):
            sys.exit(1)

    # Load test data
    test_path = Path(args.test_file)
    if not test_path.exists():
        logger.error("Test file not found: %s", test_path)
        sys.exit(1)

    qa_pairs = load_test_data(test_path, task_filter=args.task, limit=args.limit)
    logger.info(
        "Loaded %d QA pairs (task=%s, limit=%s)",
        len(qa_pairs),
        args.task or "all",
        args.limit or "none",
    )

    if not qa_pairs:
        logger.error("No QA pairs loaded. Check task filter and test file.")
        sys.exit(1)

    # Run evaluation for each model
    all_results: dict[str, dict[str, Any]] = {}

    for model_key in model_keys:
        results = run_evaluation(qa_pairs, model_key, dry_run=args.dry_run)
        aggregated = aggregate_scores(results)

        # Compute cost
        total_in = sum(r.input_tokens for r in results)
        total_out = sum(r.output_tokens for r in results)
        cost = compute_cost(total_in, total_out, model_key)

        # Print summary
        print_summary(model_key, aggregated, cost)

        # Save results
        outpath = save_results(results, model_key, aggregated, cost, args)
        all_results[model_key] = {
            "aggregated": aggregated,
            "cost_usd": cost,
            "output_path": str(outpath),
        }

    # Comparison table if multiple models
    if len(model_keys) > 1:
        print("\n" + "=" * 72)
        print("  CarbonBench Baseline — Model Comparison")
        print("=" * 72)
        print(
            f"\n  {'Model':<22} {'Primary':>9} {'Exact':>9} {'F1':>9} {'Cost':>10}"
        )
        print(f"  {'-'*22} {'-'*9} {'-'*9} {'-'*9} {'-'*10}")
        for mk in model_keys:
            agg = all_results[mk]["aggregated"]["overall"]
            cost = all_results[mk]["cost_usd"]
            name = MODEL_CONFIGS[mk]["display_name"]
            print(
                f"  {name:<22} "
                f"{agg['primary_score']:>9.4f} "
                f"{agg['exact_match']:>9.4f} "
                f"{agg['fuzzy_f1']:>9.4f} "
                f"${cost:>9.4f}"
            )
        print("=" * 72 + "\n")

    logger.info("Evaluation complete.")


if __name__ == "__main__":
    main()
