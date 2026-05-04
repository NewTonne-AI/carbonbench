#!/usr/bin/env python3
"""CarbonBench v3 evaluation — multi-provider reader + CoT + self-consistency + tool-use.

Extends evaluate_rag.py with:
  - --reader: opus-4-7 (Anthropic), gpt-4o/gpt-5 (OpenAI), gemini-pro (Google)
  - --cot: chain-of-thought prompting for T2 reasoning
  - --samples N: self-consistency (run N times, majority vote)
  - --tool-use: Python calculator tool (Anthropic only)
  - --context: v2 (existing), v3 (enhanced with cross-doc summary)
  - --method: zero-shot, naive, graphrag, hybrid

Usage:
    cd backend
    # Opus 4.7 zero-shot baseline
    python scripts/evaluate_v3.py --method zero-shot --reader opus-4-7 --cot

    # Hybrid v3 + Opus 4.7 + CoT (main experimental config)
    python scripts/evaluate_v3.py --method hybrid --reader opus-4-7 --cot --context v3

    # Top config with self-consistency
    python scripts/evaluate_v3.py --method hybrid --reader opus-4-7 --cot --context v3 --samples 5
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field, asdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
CARBONBENCH_DIR = BACKEND_DIR / "carbonbench"
RAG_CACHE_DIR = CARBONBENCH_DIR / "rag_cache"
RESULTS_DIR = CARBONBENCH_DIR / "baseline_results"

sys.path.insert(0, str(BACKEND_DIR))
sys.path.insert(0, str(SCRIPT_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

from evaluate_baseline import (  # noqa: E402
    EvalResult,
    LLMResponse,
    aggregate_scores,
    compute_cost,
    compute_score,
    load_test_data,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("v3-eval")


# ---------------------------------------------------------------------------
# Reader model configurations (expanded)
# ---------------------------------------------------------------------------

READER_CONFIGS = {
    # Anthropic
    "opus-4-7": {
        "display_name": "Claude Opus 4.7",
        "model_id": "claude-opus-4-7",
        "provider": "anthropic",
        "input_cost_per_1k": 0.015,
        "output_cost_per_1k": 0.075,
        "supports_tools": True,
    },
    "opus-4-6": {
        "display_name": "Claude Opus 4.6",
        "model_id": "claude-opus-4-6",
        "provider": "anthropic",
        "input_cost_per_1k": 0.015,
        "output_cost_per_1k": 0.075,
        "supports_tools": True,
    },
    "sonnet-4-6": {
        "display_name": "Claude Sonnet 4.6",
        "model_id": "claude-sonnet-4-6",
        "provider": "anthropic",
        "input_cost_per_1k": 0.003,
        "output_cost_per_1k": 0.015,
        "supports_tools": True,
    },
    # OpenAI
    "gpt4o": {
        "display_name": "GPT-4o",
        "model_id": "gpt-4o",
        "provider": "openai",
        "input_cost_per_1k": 0.0025,
        "output_cost_per_1k": 0.010,
        "supports_tools": False,
    },
    "gpt5": {
        "display_name": "GPT-5.4",
        "model_id": "gpt-5.4",
        "provider": "openai",
        "input_cost_per_1k": 0.005,
        "output_cost_per_1k": 0.020,
        "supports_tools": False,
    },
    # Google
    "gemini-pro": {
        "display_name": "Gemini 3.1 Pro",
        "model_id": "gemini-3.1-pro-preview",
        "provider": "google",
        "input_cost_per_1k": 0.002,
        "output_cost_per_1k": 0.012,
        "supports_tools": False,
    },
}


# ---------------------------------------------------------------------------
# System prompts
# ---------------------------------------------------------------------------

# Standard (direct answer)
STD_SYSTEM = """You are answering questions about Gold Standard carbon credit projects using the provided context.

Formatting rules (strict):
- Yes/No questions → answer exactly "Yes" or "No"
- Numeric answers → respond with just the number (include % when gold expects percent)
- List answers → respond ONLY with a JSON array of strings, e.g. ["a", "b"]
- Text answers → direct and factual
- Counts → just the integer

When pre-computed values (totals, rates, trends) are in the context, use them DIRECTLY."""


# Chain-of-thought (reasoning before answer)
COT_SYSTEM = """You are answering questions about Gold Standard carbon credit projects using the provided context.

Follow this reasoning process:
1. **Extract relevant data**: Identify the specific numbers/facts from each source document (PDD, MR, VR, Issuance) the question refers to.
2. **Compute if needed**: If the question requires a calculation (ratio, percentage, difference, trend), perform the computation step-by-step.
3. **Classify**: If the question asks for a direction/trend (increasing/decreasing/stable, exceeded/fell short), determine the classification based on the computed values.
4. **Final answer**: Output your answer on the LAST line, prefixed with "ANSWER: ".

Format rules for the final ANSWER line:
- Yes/No → "ANSWER: Yes" or "ANSWER: No"
- Numeric → "ANSWER: 30.72%" (include % when gold expects percent; use 1 decimal for percentages)
- List → "ANSWER: [\\"a\\", \\"b\\"]"
- Trend → "ANSWER: stable" / "increasing" / "decreasing"
- Counts → "ANSWER: 3" """


# T2-specific (emphasizes cross-doc reasoning)
T2_COT_SYSTEM = """You are analyzing cross-document consistency for Gold Standard carbon credit projects.

The context includes pre-computed summaries with totals, rates, and trends across multiple documents (PDD, MR, VR, Issuance).

Reasoning process for T2 (cross-document) questions:
1. **Identify the source documents**: Which documents does the question span? (e.g., PDD vs MR comparison)
2. **Extract primary values**: Pull the relevant aggregate numbers from each source.
3. **Compute the cross-doc metric**: Calculate ratios, percentages, or differences explicitly.
   - Example: delivery_pct = (MR_total / PDD_total) × 100
   - Example: verification_ratio = (VR_total / MR_total) × 100
4. **Classify if applicable**: overperforming/underperforming, increasing/decreasing/stable, etc.
5. **Final answer**: Output on the LAST line as "ANSWER: <value>".

Format for ANSWER line:
- Percentages → "ANSWER: 30.7%" (1 decimal)
- Ratios → "ANSWER: 0.86" (2 decimals)
- Trends → "ANSWER: stable" (single word)
- Yes/No → "ANSWER: Yes" or "ANSWER: No"
- Raw values → include units "ANSWER: 194,727 tCO2e" """


def get_system_prompt(task: str, use_cot: bool) -> str:
    if not use_cot:
        return STD_SYSTEM
    if task == "T2":
        return T2_COT_SYSTEM
    return COT_SYSTEM


def extract_answer_from_cot(text: str) -> str:
    """Extract the final answer line from a CoT response."""
    # Look for "ANSWER:" (case-insensitive) on a line
    match = re.search(r"ANSWER\s*:\s*(.+?)(?:\n|$)", text, re.IGNORECASE | re.DOTALL)
    if match:
        return match.group(1).strip()
    # Fallback: last non-empty line
    lines = [ln.strip() for ln in text.strip().split("\n") if ln.strip()]
    if lines:
        return lines[-1]
    return text.strip()


# ---------------------------------------------------------------------------
# Provider-specific LLM callers
# ---------------------------------------------------------------------------


def call_anthropic(
    system: str,
    user: str,
    model_id: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    tools: Optional[list] = None,
) -> LLMResponse:
    """Call Anthropic Claude API (supports prompt caching + tools).

    Opus 4.7 deprecates the `temperature` param — skip it for that model.
    """
    import anthropic

    client = anthropic.Anthropic()
    t0 = time.monotonic()
    # Opus 4.7 doesn't accept temperature
    supports_temperature = "opus-4-7" not in model_id
    try:
        kwargs = {
            "model": model_id,
            "max_tokens": max_tokens,
            "system": [
                {
                    "type": "text",
                    "text": system,
                    "cache_control": {"type": "ephemeral"},
                }
            ],
            "messages": [{"role": "user", "content": user}],
        }
        if supports_temperature:
            kwargs["temperature"] = temperature
        if tools:
            kwargs["tools"] = tools
            kwargs["tool_choice"] = {"type": "auto"}
        response = client.messages.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000
        # Concatenate text blocks (ignore tool_use blocks for simple case)
        text_parts = []
        for block in response.content:
            if block.type == "text":
                text_parts.append(block.text)
        text = "\n".join(text_parts)
        return LLMResponse(
            text=text,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            latency_ms=latency,
        )
    except Exception as e:  # noqa: BLE001
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=str(e))


def call_anthropic_tool_loop(
    system: str,
    user: str,
    model_id: str,
    max_tokens: int = 2048,
    max_turns: int = 5,
) -> LLMResponse:
    """Anthropic call with Python calculator tool — multi-turn loop.

    Exposes `python_calc` tool that evaluates safe math expressions.
    Runs until model produces a final text response or hits max_turns.
    """
    import anthropic

    tools = [
        {
            "name": "python_calc",
            "description": (
                "Evaluate a Python arithmetic expression. Supports +, -, *, /, //, %, **, "
                "parentheses, and basic math functions (abs, round, min, max, sum, pow). "
                "Use this for ALL numeric computations — ratios, percentages, aggregates."
            ),
            "input_schema": {
                "type": "object",
                "properties": {
                    "expression": {
                        "type": "string",
                        "description": "Python arithmetic expression, e.g., '(14995/14504 - 1) * 100'",
                    }
                },
                "required": ["expression"],
            },
        }
    ]

    client = anthropic.Anthropic()
    t0 = time.monotonic()
    total_input = 0
    total_output = 0
    messages = [{"role": "user", "content": user}]
    supports_temperature = "opus-4-7" not in model_id

    try:
        for _turn in range(max_turns):
            kwargs = {
                "model": model_id,
                "max_tokens": max_tokens,
                "system": [
                    {
                        "type": "text",
                        "text": system,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                "tools": tools,
                "messages": messages,
            }
            if supports_temperature:
                kwargs["temperature"] = 0.0
            response = client.messages.create(**kwargs)
            total_input += response.usage.input_tokens
            total_output += response.usage.output_tokens

            if response.stop_reason == "tool_use":
                # Execute tool calls and continue
                tool_results = []
                for block in response.content:
                    if block.type == "tool_use":
                        result = _eval_safe(block.input.get("expression", ""))
                        tool_results.append({
                            "type": "tool_result",
                            "tool_use_id": block.id,
                            "content": str(result),
                        })
                messages.append({"role": "assistant", "content": response.content})
                messages.append({"role": "user", "content": tool_results})
                continue

            # Final response
            text_parts = [b.text for b in response.content if b.type == "text"]
            latency = (time.monotonic() - t0) * 1000
            return LLMResponse(
                text="\n".join(text_parts),
                input_tokens=total_input,
                output_tokens=total_output,
                latency_ms=latency,
            )

        # Exhausted turns
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(
            text="",
            input_tokens=total_input,
            output_tokens=total_output,
            latency_ms=latency,
            error="max_turns_exhausted",
        )
    except Exception as e:  # noqa: BLE001
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=total_input, output_tokens=total_output,
                           latency_ms=latency, error=str(e))


_SAFE_MATH_FNS = {"abs": abs, "round": round, "min": min, "max": max, "sum": sum, "pow": pow}


def _eval_safe(expr: str) -> str:
    """Safely evaluate a numeric expression."""
    if not expr or len(expr) > 200:
        return "ERROR: invalid expression"
    # Only allow numbers, operators, parentheses, commas, whitespace, and safe functions
    allowed = set("0123456789+-*/()%. ,")
    allowed_names = set(_SAFE_MATH_FNS.keys())
    # Strip function names first
    test = expr
    for fn in allowed_names:
        test = test.replace(fn, "")
    if not all(c in allowed for c in test):
        return f"ERROR: disallowed characters in '{expr}'"
    try:
        result = eval(expr, {"__builtins__": {}}, _SAFE_MATH_FNS)
        return f"{result}"
    except Exception as e:  # noqa: BLE001
        return f"ERROR: {e}"


def call_openai(
    system: str, user: str, model_id: str, max_tokens: int = 1024, temperature: float = 0.0,
) -> LLMResponse:
    import openai

    client = openai.OpenAI()
    t0 = time.monotonic()
    try:
        token_param = "max_completion_tokens" if "gpt-5" in model_id else "max_tokens"
        kwargs = {
            "model": model_id,
            token_param: max_tokens,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
        }
        if "gpt-5" not in model_id:  # gpt-5 doesn't support temperature
            kwargs["temperature"] = temperature
        response = client.chat.completions.create(**kwargs)
        latency = (time.monotonic() - t0) * 1000
        text = response.choices[0].message.content or ""
        usage = response.usage
        return LLMResponse(
            text=text,
            input_tokens=usage.prompt_tokens if usage else 0,
            output_tokens=usage.completion_tokens if usage else 0,
            latency_ms=latency,
        )
    except Exception as e:  # noqa: BLE001
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=latency, error=str(e))


def call_llm(
    system: str,
    user: str,
    reader_key: str,
    max_tokens: int = 1024,
    temperature: float = 0.0,
    tool_use: bool = False,
) -> LLMResponse:
    """Unified LLM dispatch."""
    config = READER_CONFIGS[reader_key]
    provider = config["provider"]
    model_id = config["model_id"]

    if provider == "anthropic":
        if tool_use and config.get("supports_tools"):
            return call_anthropic_tool_loop(system, user, model_id, max_tokens)
        return call_anthropic(system, user, model_id, max_tokens, temperature)
    elif provider == "openai":
        return call_openai(system, user, model_id, max_tokens, temperature)
    else:
        return LLMResponse(text="", input_tokens=0, output_tokens=0, latency_ms=0.0,
                           error=f"provider {provider} not implemented in v3")


# ---------------------------------------------------------------------------
# Context loading (reuse from evaluate_rag via import)
# ---------------------------------------------------------------------------


def load_kg_contexts(version: str = "v2") -> dict[str, str]:
    """Load all cached KG contexts. version=v3 looks for *_kg_v3.json first."""
    contexts = {}
    if version == "v3":
        for f in sorted(RAG_CACHE_DIR.glob("*_kg_v3.json")):
            gs_id = f.stem.replace("_kg_v3", "")
            with open(f) as fh:
                data = json.load(fh)
            contexts[gs_id] = data.get("context_text", "")
    # Fall back to / supplement with v2
    for f in sorted(RAG_CACHE_DIR.glob("*_kg.json")):
        gs_id = f.stem.replace("_kg", "")
        if gs_id not in contexts:
            with open(f) as fh:
                data = json.load(fh)
            contexts[gs_id] = data.get("context_text", "")
    return contexts


def build_user_prompt(question: str, context: str, answer_type: Optional[str] = None) -> str:
    """Build the user message with context + question."""
    hint = ""
    if answer_type == "list":
        hint = "\n[Answer format: JSON array of strings only]"
    elif answer_type == "numeric":
        hint = "\n[Answer format: number only]"
    elif answer_type == "boolean":
        hint = "\n[Answer format: Yes or No only]"
    ctx_part = f"=== Context ===\n{context}\n\n---\n" if context else ""
    return f"{ctx_part}Question: {question}{hint}"


# ---------------------------------------------------------------------------
# Self-consistency voting
# ---------------------------------------------------------------------------


def majority_vote(answers: list[str], answer_type: str) -> str:
    """Vote across N samples. Normalizes answers before counting."""
    if not answers:
        return ""
    if len(answers) == 1:
        return answers[0]

    def normalize(a: str) -> str:
        a = a.strip().lower()
        # Strip surrounding punctuation
        a = a.strip(".,;:!?\"'()")
        # For yes/no, take first word
        if answer_type == "boolean":
            for w in a.split():
                if w.strip(".,;:") in {"yes", "true"}:
                    return "yes"
                if w.strip(".,;:") in {"no", "false"}:
                    return "no"
        # For numeric, extract first number
        if answer_type == "numeric":
            m = re.search(r"-?\d+\.?\d*%?", a)
            if m:
                return m.group()
        return a

    normalized = [normalize(a) for a in answers]
    counts = Counter(normalized)
    # Return the original answer corresponding to most common normalized form
    most_common_norm, _ = counts.most_common(1)[0]
    for orig, norm in zip(answers, normalized):
        if norm == most_common_norm:
            return orig
    return answers[0]


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def _score_single(
    qa: dict,
    method: str,
    reader_key: str,
    kg_contexts: dict[str, str],
    use_cot: bool,
    samples: int,
    tool_use: bool,
) -> EvalResult:
    qa_id = qa["id"]
    question = qa["question"]
    gold = qa["answer"]
    answer_type = qa["answer_type"]
    task = qa["task"]
    subtask = qa.get("subtask")
    difficulty = qa["difficulty"]
    gs_id = qa.get("project_gs_id", "")

    if method == "zero-shot":
        context = ""
    else:
        context = kg_contexts.get(gs_id, "")

    system = get_system_prompt(task, use_cot)
    user = build_user_prompt(question, context, answer_type)

    preds = []
    total_input = 0
    total_output = 0
    latencies = []
    errors = []
    for s in range(samples):
        temp = 0.0 if samples == 1 else (0.7 if s > 0 else 0.0)
        resp = call_llm(
            system,
            user,
            reader_key,
            max_tokens=2048 if (use_cot or tool_use) else 512,
            temperature=temp,
            tool_use=tool_use,
        )
        total_input += resp.input_tokens
        total_output += resp.output_tokens
        latencies.append(resp.latency_ms)
        if resp.error:
            errors.append(resp.error)
            continue
        pred_text = resp.text
        if use_cot:
            pred_text = extract_answer_from_cot(pred_text)
        preds.append(pred_text)

    if not preds:
        predicted = ""
        error_str = "; ".join(errors) if errors else "no_preds"
    else:
        predicted = majority_vote(preds, answer_type) if samples > 1 else preds[0]
        error_str = None

    scores = compute_score(predicted, gold, answer_type)

    return EvalResult(
        qa_id=qa_id, task=task, subtask=subtask, difficulty=difficulty,
        answer_type=answer_type, question=question, gold_answer=gold,
        predicted_answer=predicted, scores=scores,
        input_tokens=total_input, output_tokens=total_output,
        latency_ms=sum(latencies) / max(len(latencies), 1),
        error=error_str,
    )


def run_evaluation(
    qa_pairs: list[dict],
    method: str,
    reader_key: str,
    kg_contexts: dict[str, str],
    use_cot: bool = False,
    samples: int = 1,
    tool_use: bool = False,
    max_workers: int = 6,
) -> list[EvalResult]:
    logger.info(
        "Starting: method=%s, reader=%s (%s), cot=%s, samples=%d, tool_use=%s, qa=%d, workers=%d",
        method, reader_key, READER_CONFIGS[reader_key]["display_name"],
        use_cot, samples, tool_use, len(qa_pairs), max_workers,
    )
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: list[Optional[EvalResult]] = [None] * len(qa_pairs)
    done = 0
    correct = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = {
            pool.submit(_score_single, qa, method, reader_key, kg_contexts,
                        use_cot, samples, tool_use): i
            for i, qa in enumerate(qa_pairs)
        }
        for f in as_completed(futures):
            i = futures[f]
            try:
                results[i] = f.result()
                done += 1
                correct += results[i].scores.get("primary", 0)
                if done % 25 == 0 or done == len(qa_pairs):
                    logger.info("  Progress %d/%d — primary so far: %.3f",
                                done, len(qa_pairs), correct / done)
            except Exception as e:  # noqa: BLE001
                logger.warning("QA %s failed: %s", qa_pairs[i].get("id"), e)

    return [r for r in results if r is not None]


# ---------------------------------------------------------------------------
# Save output
# ---------------------------------------------------------------------------


def save_results(results: list[EvalResult], output_path: Path, metadata: dict) -> None:
    aggregated = aggregate_scores(results)
    output = {
        "metadata": {**metadata, "timestamp": datetime.now(timezone.utc).isoformat()},
        "aggregated": aggregated,
        "per_qa_results": [
            {
                "id": r.qa_id, "task": r.task, "subtask": r.subtask,
                "difficulty": r.difficulty, "answer_type": r.answer_type,
                "question": r.question, "gold_answer": r.gold_answer,
                "predicted_answer": r.predicted_answer, "scores": r.scores,
                "input_tokens": r.input_tokens, "output_tokens": r.output_tokens,
                "latency_ms": r.latency_ms, "error": r.error,
            }
            for r in results
        ],
    }
    with open(output_path, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)
    logger.info("Saved %s", output_path)


# ---------------------------------------------------------------------------
# Custom cost for v3 readers
# ---------------------------------------------------------------------------


def compute_cost_v3(input_tokens: int, output_tokens: int, reader_key: str) -> float:
    c = READER_CONFIGS[reader_key]
    return round(
        (input_tokens / 1000) * c["input_cost_per_1k"]
        + (output_tokens / 1000) * c["output_cost_per_1k"],
        4,
    )


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["zero-shot", "graphrag", "hybrid"], required=True)
    ap.add_argument("--reader", choices=list(READER_CONFIGS.keys()), default="opus-4-7")
    ap.add_argument("--cot", action="store_true", help="Chain-of-thought prompting")
    ap.add_argument("--samples", type=int, default=1, help="Self-consistency samples")
    ap.add_argument("--tool-use", action="store_true", help="Enable Python calculator tool")
    ap.add_argument("--context", choices=["v2", "v3"], default="v2", help="KG context version")
    ap.add_argument("--task", choices=["T1", "T2", "T3"], default=None, help="Filter by task")
    ap.add_argument("--limit", type=int, default=None, help="Limit number of QAs")
    ap.add_argument("--output", type=str, default=None, help="Output file path")
    ap.add_argument("--data", type=str, default=str(CARBONBENCH_DIR / "carbonbench_test.jsonl"))
    args = ap.parse_args()

    # Load data
    qa_pairs = load_test_data(Path(args.data), task_filter=args.task, limit=args.limit)
    logger.info("Loaded %d QAs", len(qa_pairs))

    # Load KG contexts if using graphrag/hybrid
    if args.method in ("graphrag", "hybrid"):
        kg_contexts = load_kg_contexts(args.context)
        logger.info("Loaded KG contexts (%s): %d projects", args.context, len(kg_contexts))
    else:
        kg_contexts = {}

    # Run eval
    t0 = time.monotonic()
    results = run_evaluation(
        qa_pairs=qa_pairs,
        method=args.method,
        reader_key=args.reader,
        kg_contexts=kg_contexts,
        use_cot=args.cot,
        samples=args.samples,
        tool_use=args.tool_use,
    )
    elapsed = time.monotonic() - t0

    # Determine output path
    if args.output:
        output_path = Path(args.output)
    else:
        parts = [args.method, args.reader]
        if args.cot:
            parts.append("cot")
        if args.samples > 1:
            parts.append(f"sc{args.samples}")
        if args.tool_use:
            parts.append("tool")
        if args.context != "v2":
            parts.append(args.context)
        if args.task:
            parts.append(args.task)
        output_path = RESULTS_DIR / ("v3_" + "_".join(parts) + ".json")

    # Compute cost with v3 pricing
    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    cost = compute_cost_v3(total_in, total_out, args.reader)

    metadata = {
        "method": args.method,
        "reader": args.reader,
        "reader_display": READER_CONFIGS[args.reader]["display_name"],
        "cot": args.cot,
        "samples": args.samples,
        "tool_use": args.tool_use,
        "context_version": args.context,
        "task_filter": args.task,
        "total_qas": len(qa_pairs),
        "total_input_tokens": total_in,
        "total_output_tokens": total_out,
        "total_cost_usd": cost,
        "elapsed_seconds": round(elapsed, 1),
        "_cost_key": args.reader,
    }

    save_results(results, output_path, metadata)

    # Brief summary
    primary = sum(r.scores.get("primary", 0) for r in results) / len(results) if results else 0
    logger.info("DONE: primary=%.4f, cost=$%.3f, elapsed=%.0fs, output=%s",
                primary, cost, elapsed, output_path)
    # Per-task
    by_task = defaultdict(list)
    for r in results:
        by_task[r.task].append(r.scores.get("primary", 0))
    for task in sorted(by_task.keys()):
        mean_score = sum(by_task[task]) / len(by_task[task])
        print(f"  {task}: {mean_score:.4f} (n={len(by_task[task])})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
