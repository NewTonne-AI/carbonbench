#!/usr/bin/env python3
"""CarbonBench T2 diagnostic scorer.

Provides unit-aware numeric matching, categorical keyword matching, and
LLM-as-judge scoring to isolate metric artifacts from real reasoning failures
in T2 (cross-document reasoning) evaluation.

Reuses `_normalize`, `_extract_numbers`, `score_boolean` from
`evaluate_baseline.py` (same directory).

Main entry point:
    from score_t2 import score_t2_composite
    result = score_t2_composite(pred, gold, subtask, answer_type, question)
    # result = {
    #     "numeric_normalized": 1.0,
    #     "boolean_robust": 0.0,
    #     "categorical": 1.0,
    #     "fuzzy_f1_orig": 0.15,    # for comparison
    #     "numeric_orig": 0.0,       # for comparison
    # }

Run as module for unit tests:
    cd backend && python -m scripts.score_t2 --self-test
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path
from typing import Optional

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))

from evaluate_baseline import (  # noqa: E402
    _extract_numbers,
    _normalize,
    score_fuzzy_f1,
    score_numeric,
)

# ---------------------------------------------------------------------------
# 1. Unit-aware numeric matching
# ---------------------------------------------------------------------------


def _detect_unit(text: str, num_str: str, position: int) -> str:
    """Detect the unit immediately following a number.

    Returns one of: "percent", "ratio_decimal", "tco2e", "credits", "unknown".
    """
    tail = text[position + len(num_str):position + len(num_str) + 20].strip().lower()
    if tail.startswith("%") or "percent" in tail[:12]:
        return "percent"
    if tail.startswith("tco2") or "tonne" in tail[:12] or "tco2e" in tail[:12]:
        return "tco2e"
    if "credit" in tail[:12]:
        return "credits"
    return "unknown"


def _extract_numbers_with_units(text: str) -> list[tuple[float, str]]:
    """Extract numbers paired with their immediate unit."""
    cleaned = str(text).replace(",", "")
    out: list[tuple[float, str]] = []
    for m in re.finditer(r"-?\d+\.?\d*(?:e[+-]?\d+)?", cleaned, re.IGNORECASE):
        try:
            val = float(m.group())
        except ValueError:
            continue
        unit = _detect_unit(cleaned, m.group(), m.start())
        # Heuristic: value between 0 and 1 with no unit → probably a decimal ratio
        if unit == "unknown" and 0 < abs(val) < 1:
            unit = "ratio_decimal"
        out.append((val, unit))
    return out


def _candidates(val: float, unit: str) -> list[float]:
    """Produce equivalent representations for cross-unit matching.

    Handles the percent ↔ decimal ambiguity that causes ~18% of T2 failures.
    """
    cands = {val}
    if unit == "ratio_decimal":
        # 0.3072 → 30.72% equivalent
        cands.add(val * 100)
    elif unit == "percent":
        # 30.72% → 0.3072 equivalent
        cands.add(val / 100)
    elif unit == "unknown":
        # Try both transforms conservatively
        if abs(val) < 10:
            cands.add(val * 100)
        if abs(val) > 10:
            cands.add(val / 100)
    return list(cands)


def _relative_match(
    pred_val: float,
    gold_val: float,
    tol_rel: float,
    tol_abs: float,
) -> bool:
    """Match within relative tolerance, or absolute tolerance for tiny gold."""
    if gold_val == 0:
        return abs(pred_val) <= tol_abs
    rel = abs(pred_val - gold_val) / abs(gold_val)
    if rel <= tol_rel:
        return True
    # For near-zero targets, also check absolute
    if abs(gold_val) < 5 and abs(pred_val - gold_val) <= tol_abs:
        return True
    return False


def _primary_gold_number(gold_pairs: list[tuple[float, str]]) -> Optional[tuple[float, str]]:
    """Identify the semantically primary gold number.

    Heuristic: when gold has a percentage value, the LAST percentage is typically
    the summary claim (e.g., "Variation: 184%", "Issuance rate: 103.39%",
    "End-to-end: 37% of PDD estimate"). Falls back to the first extracted number.

    This prevents over-matching when gold lists operand numbers (like period-level
    reductions) whose values happen to also appear in pred without pred having
    actually computed the primary metric.
    """
    if not gold_pairs:
        return None
    percents = [(v, u) for v, u in gold_pairs if u == "percent"]
    if percents:
        return percents[-1]
    return gold_pairs[0]


def score_numeric_normalized(
    predicted: str,
    gold: str,
    tol_rel: float = 0.05,
    tol_abs: float = 0.5,
) -> dict[str, float | str]:
    """Unit-normalized numeric match.

    Extracts numbers with units from both pred and gold. Identifies the primary
    gold number (last percentage, or first number otherwise). For each pred
    number, generates candidate transforms (×100, ÷100) and checks against the
    primary gold number within tolerance.

    Returns dict with `score` (0.0 or 1.0) and `transform` ("identity"/"×100"/"÷100"/None).
    """
    gold_pairs = _extract_numbers_with_units(gold)
    pred_pairs = _extract_numbers_with_units(predicted)

    if not gold_pairs:
        return {"score": 0.0, "transform": None, "reason": "no_gold_number"}
    if not pred_pairs:
        return {"score": 0.0, "transform": None, "reason": "no_pred_number"}

    primary = _primary_gold_number(gold_pairs)
    if primary is None:
        return {"score": 0.0, "transform": None, "reason": "no_primary"}
    gold_val, gold_unit = primary

    # Try each pred number × each candidate transform
    # For gold_val == 0, skip unit transforms (any small number would falsely
    # pass the absolute tolerance; require the pred unit to match gold's).
    for pred_val, pred_unit in pred_pairs:
        if gold_val == 0:
            candidates = [pred_val] if (pred_unit == gold_unit or pred_unit == "unknown") else []
        else:
            candidates = _candidates(pred_val, pred_unit)
        for cand in candidates:
            if _relative_match(cand, gold_val, tol_rel, tol_abs):
                if cand == pred_val:
                    transform = "identity"
                elif abs(cand - pred_val * 100) < 1e-9:
                    transform = "×100"
                else:
                    transform = "÷100"
                return {
                    "score": 1.0,
                    "transform": transform,
                    "gold_val": gold_val,
                    "gold_unit": gold_unit,
                    "pred_val": pred_val,
                    "pred_unit": pred_unit,
                    "matched_cand": cand,
                }

    return {
        "score": 0.0,
        "transform": None,
        "gold_val": gold_val,
        "gold_unit": gold_unit,
        "pred_val": pred_pairs[0][0],
        "pred_unit": pred_pairs[0][1],
    }


# ---------------------------------------------------------------------------
# 2. Punctuation-robust boolean
# ---------------------------------------------------------------------------

YES_WORDS = {"yes", "true", "correct", "affirmative", "1"}
NO_WORDS = {"no", "false", "incorrect", "negative", "0"}


def _extract_bool(text: str) -> Optional[bool]:
    """Extract the first boolean signal from text, robust to punctuation."""
    # Normalize punctuation: strip surrounding punctuation from each token
    for raw in text.strip().lower().split():
        token = raw.strip(".,;:!?()\"'")
        if token in YES_WORDS:
            return True
        if token in NO_WORDS:
            return False
    return None


def score_boolean_robust(predicted: str, gold: str) -> float:
    """Yes/No comparison robust to punctuation (fixes 'No, ...' bug)."""
    pred_bool = _extract_bool(predicted)
    gold_bool = _extract_bool(gold)
    if pred_bool is None or gold_bool is None:
        return 1.0 if _normalize(predicted) == _normalize(gold) else 0.0
    return 1.0 if pred_bool == gold_bool else 0.0


# ---------------------------------------------------------------------------
# 3. Categorical vocabulary (filled in Phase A-3)
# ---------------------------------------------------------------------------

# Vocabularies extracted from backend/scripts/generate_qa_t2.py
# Each vocab maps category_id → list of accepted keyword phrases (case-insensitive).
# Phrases are checked as substrings in normalized text; longer phrases checked first.

VOCABULARIES: dict[str, dict[str, list[str]]] = {
    # T2e: trend classification (line 722-726)
    "t2e_trend": {
        "increasing": ["increasing", "rising", "upward", "grew", "growing", "trending up", "on the rise"],
        "decreasing": ["decreasing", "falling", "downward", "declining", "dropped", "trending down", "on the decline"],
        "stable": ["stable", "flat", "unchanged", "steady", "consistent", "no trend", "no change", "roughly the same"],
    },
    # T2a: direction (line 105)
    "t2a_direction": {
        "exceeded": ["exceeded", "surpassed", "above", "over-delivered", "overperformed", "met and exceeded"],
        "fell_short_of": ["fell short of", "fell short", "below", "under-delivered", "missed", "underperformed",
                           "did not meet", "did not reach"],
    },
    # T2a: performance class (line 132-138)
    "t2a_perf_class": {
        "severely_underperforming": ["severely underperforming", "severely under-performing", "severely below",
                                       "far below", "drastically underperforming", "massively underperforming"],
        "underperforming": ["underperforming", "under-performing", "below target", "missed target", "below expected"],
        "performing_within_expected_range": ["performing within expected", "within expected range", "on target",
                                               "on-target", "met expected", "as expected", "within range"],
        "significantly_overperforming": ["significantly overperforming", "significantly over-performing",
                                           "significantly above", "far above", "massively overperforming",
                                           "significantly exceeding", "significantly outperformed"],
    },
    # T2c: consistency (line 394)
    "t2c_consistency": {
        "consistent": ["consistent", "all <10%", "stable", "uniform", "similar across"],
        "variable": ["variable", "inconsistent", "differing", "varied", "differ significantly"],
    },
    # T2d: bottleneck stage (line 542-546)
    "t2d_bottleneck": {
        "PDD→MR": ["pdd→mr", "pdd to mr", "pdd-mr", "pdd → mr", "estimate to monitoring", "monitoring stage",
                    "from pdd", "between pdd and mr"],
        "MR→VR": ["mr→vr", "mr to vr", "mr-vr", "mr → vr", "monitoring to verification", "verification stage",
                   "between mr and vr"],
        "VR→Issuance": ["vr→issuance", "vr to issuance", "vr-issuance", "vr → issuance", "verification to issuance",
                         "issuance stage", "between vr and issuance", "buffer", "final issuance"],
    },
}


def _find_category(text: str, vocabulary: dict[str, list[str]]) -> Optional[str]:
    """Find the first category whose keyword appears in normalized text.

    Longer phrases are matched first to prevent false positives
    (e.g., "severely underperforming" before "underperforming").
    """
    haystack = text.lower()
    # Sort all (category, phrase) pairs by phrase length desc for longest-first matching
    candidates: list[tuple[str, str]] = []
    for cat_id, phrases in vocabulary.items():
        for phrase in phrases:
            candidates.append((cat_id, phrase.lower()))
    candidates.sort(key=lambda x: -len(x[1]))

    for cat_id, phrase in candidates:
        if phrase in haystack:
            return cat_id
    return None


def score_categorical(predicted: str, gold: str, vocab_key: str) -> dict[str, float | str | None]:
    """Keyword-based categorical match.

    Returns 1.0 if pred and gold map to the same category; 0.0 otherwise.
    If either side has no recognizable category, returns 0.0 with a "no_match" note.
    """
    if vocab_key not in VOCABULARIES:
        return {"score": 0.0, "matched": None, "note": f"unknown_vocab_{vocab_key}"}

    vocab = VOCABULARIES[vocab_key]
    gold_cat = _find_category(gold, vocab)
    pred_cat = _find_category(predicted, vocab)

    if gold_cat is None:
        return {"score": 0.0, "gold_cat": None, "pred_cat": pred_cat, "note": "gold_no_category"}
    if pred_cat is None:
        return {"score": 0.0, "gold_cat": gold_cat, "pred_cat": None, "note": "pred_no_category"}

    return {
        "score": 1.0 if pred_cat == gold_cat else 0.0,
        "gold_cat": gold_cat,
        "pred_cat": pred_cat,
    }


# ---------------------------------------------------------------------------
# 4. LLM-judge — Claude Haiku semantic verification
# ---------------------------------------------------------------------------

LLM_JUDGE_SYSTEM = """You are an impartial grader for a cross-document reasoning benchmark on carbon credit projects.

Your job: decide whether a model's predicted answer correctly conveys the same substantive claim as the reference (gold) answer.

Rules:
- A prediction is CORRECT if its key quantitative value is within 5% of the gold's key value (or within 0.5 percentage points when gold is near zero) AND its directional/categorical classification (e.g., exceeded/fell short, increasing/stable/decreasing, higher/lower) matches the gold's.
- Phrasing differences, units differences (decimal vs percent), and brevity DO NOT make a prediction wrong if the substantive claim is correct.
- A prediction is INCORRECT if the key number is substantively wrong, the direction/category is wrong, or the prediction hallucinates / declines to answer.
- Respond with exactly one word: CORRECT or INCORRECT."""


LLM_JUDGE_USER_TEMPLATE = """Question: {question}

Reference (gold) answer:
{gold}

Model's predicted answer:
{predicted}

Grade: CORRECT or INCORRECT?"""


def _call_anthropic_judge(
    question: str,
    gold: str,
    predicted: str,
    model: str,
) -> tuple[Optional[float], int, int]:
    """Single synchronous call to Claude for grading.

    Returns (score, input_tokens, output_tokens). score is 1.0/0.0 or None on error.
    Retries up to 3 times on rate-limit or transient errors.
    """
    try:
        import anthropic
    except ImportError:
        return (None, 0, 0)

    import time

    client = anthropic.Anthropic()
    for attempt in range(3):
        try:
            response = client.messages.create(
                model=model,
                max_tokens=16,
                system=[
                    {
                        "type": "text",
                        "text": LLM_JUDGE_SYSTEM,
                        "cache_control": {"type": "ephemeral"},
                    }
                ],
                messages=[
                    {
                        "role": "user",
                        "content": LLM_JUDGE_USER_TEMPLATE.format(
                            question=question[:500],
                            gold=gold[:500],
                            predicted=predicted[:1000],
                        ),
                    }
                ],
            )
            text = (response.content[0].text if response.content else "").strip().upper()
            itok = response.usage.input_tokens
            otok = response.usage.output_tokens
            if "CORRECT" in text and "INCORRECT" not in text:
                return (1.0, itok, otok)
            if "INCORRECT" in text:
                return (0.0, itok, otok)
            return (None, itok, otok)
        except Exception as e:  # noqa: BLE001
            msg = str(e).lower()
            if "rate" in msg or "overload" in msg or "timeout" in msg:
                time.sleep(2 ** attempt)
                continue
            return (None, 0, 0)
    return (None, 0, 0)


def score_llm_judge_batch(
    items: list[dict],
    model: str = "claude-opus-4-7",
    max_workers: int = 8,
    progress: bool = True,
) -> list[dict]:
    """Concurrent LLM-judge scoring.

    Input: list of dicts each with keys `question`, `gold`, `predicted`.
    Output: list of dicts each with `score` (0/1/None), `input_tokens`, `output_tokens`.
    """
    from concurrent.futures import ThreadPoolExecutor, as_completed

    results: list[Optional[dict]] = [None] * len(items)

    def _run(idx: int, item: dict) -> tuple[int, dict]:
        score, itok, otok = _call_anthropic_judge(
            item.get("question", ""),
            item.get("gold", ""),
            item.get("predicted", ""),
            model,
        )
        return idx, {"score": score, "input_tokens": itok, "output_tokens": otok}

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run, i, it) for i, it in enumerate(items)]
        done = 0
        for f in as_completed(futures):
            idx, res = f.result()
            results[idx] = res
            done += 1
            if progress and done % 50 == 0:
                print(f"  LLM-judge: {done}/{len(items)}", file=sys.stderr)

    # type-narrow: no Nones remain
    return [r if r is not None else {"score": None, "input_tokens": 0, "output_tokens": 0}
            for r in results]


# ---------------------------------------------------------------------------
# 5. Composite dispatcher
# ---------------------------------------------------------------------------


def score_t2_composite(
    predicted: str,
    gold: str,
    subtask: str,
    answer_type: str,
    question: str = "",
    include_llm_judge: bool = False,
) -> dict[str, float | dict]:
    """Compute all diagnostic dimensions for a T2 QA.

    Returns dict with:
        - numeric_normalized: 0/1 with transform annotation
        - boolean_robust: 0/1 (fixes punctuation bug)
        - categorical: 0/1 (when applicable)
        - fuzzy_f1_orig: for reference
        - numeric_orig: for reference (old score_numeric behavior)
    """
    result: dict[str, float | dict] = {
        "fuzzy_f1_orig": round(score_fuzzy_f1(predicted, gold), 4),
        "numeric_orig": score_numeric(predicted, gold),
    }

    # Numeric normalized — always compute for QAs with numeric content
    num_result = score_numeric_normalized(predicted, gold)
    result["numeric_normalized"] = num_result

    # Boolean robust — always compute for boolean answers
    if answer_type == "boolean":
        result["boolean_robust"] = score_boolean_robust(predicted, gold)

    # Categorical — depends on subtask (implemented in Task 3)
    vocab_key = _subtask_to_vocab_key(subtask, question, gold)
    if vocab_key:
        result["categorical"] = score_categorical(predicted, gold, vocab_key)

    return result


def _subtask_to_vocab_key(subtask: str, question: str, gold: str) -> Optional[str]:
    """Decide which categorical vocabulary to apply (stub — Task 3)."""
    if subtask == "T2e" and "trend" in question.lower():
        return "t2e_trend"
    if subtask == "T2a" and ("overperforming" in gold.lower() or "underperforming" in gold.lower()):
        return "t2a_perf_class"
    if subtask == "T2a" and ("exceeded" in gold.lower() or "fell short" in gold.lower()):
        return "t2a_direction"
    if subtask == "T2c" and ("consistent" in gold.lower() or "variable" in gold.lower()):
        return "t2c_consistency"
    if subtask == "T2d" and ("pdd→mr" in gold.lower() or "mr→vr" in gold.lower()
                              or "vr→issuance" in gold.lower()):
        return "t2d_bottleneck"
    return None


# ---------------------------------------------------------------------------
# Self-tests
# ---------------------------------------------------------------------------


NUMERIC_TEST_CASES = [
    # (pred, gold, expected_score, description)
    # Format-ambiguity cases (the 18% failure class)
    ("0.3072", "30.72%", 1.0, "decimal ↔ percent equivalence"),
    ("30.72", "30.72%", 1.0, "no-unit ↔ percent"),
    ("30.7", "30.72%", 1.0, "within 5% relative tolerance"),
    ("0.3072 ratio", "30.72%", 1.0, "explicit ratio keyword"),
    # Zero-case (gold has 0%)
    ("0.02%", "0.0%", 1.0, "gold=0, pred within 0.5pp absolute"),
    ("0.6%", "0.0%", 0.0, "gold=0, pred outside 0.5pp"),
    # Clear numeric failures
    ("50%", "30.72%", 0.0, "real numeric error"),
    ("100", "30", 0.0, "clearly different"),
    # Primary number extraction
    ("Issuance rate: 30.7%. Total monitored: 194,727 tCO2e.", "30.72%", 1.0, "first number in prose"),
    ("The rate is 30.72 percent", "30.72%", 1.0, "percent keyword"),
    # Edge case: 103.39 vs 0.979252 (from real data — different concepts)
    ("0.979252", "103.39%", 0.0, "pred 0.979 (97.9%) vs gold 103.39% — genuinely different"),
    # Integer counts
    ("3", "2", 0.0, "integer mismatch"),
    ("3", "3", 1.0, "integer match"),
    ("2.98", "3", 1.0, "integer within tolerance"),
    # Primary-number extraction from multi-number reasoning gold
    # Gold has operand numbers + summary %. Pred must match the summary %, not operands.
    (
        "1st period: 368,335 tCO2e, 2nd period: 645,848 tCO2e, 3rd: 407,930, 4th: 227,552. Shows decrease.",
        "Highest: 645,848 tCO2e (2022), Lowest: 227,552 tCO2e. Variation: 184%.",
        0.0,
        "OVER-MATCH GUARD: pred lists operands but doesn't compute the 184% variation",
    ),
    (
        "The variation is 184%.",
        "Highest: 645,848 tCO2e (2022), Lowest: 227,552 tCO2e. Variation: 184%.",
        1.0,
        "pred correctly computes the variation percentage",
    ),
    (
        "Total actual: 1,072,662 tCO2e. Total estimated: 5,857,537. Fell short by 81.6%.",
        "Total actual: 1,072,662 tCO2e. Total estimated: 5,857,537. The project fell short by 81.7%.",
        1.0,
        "both pred and gold have last-% near each other",
    ),
    (
        "The project fell short by 50%.",
        "Total actual: 1,072,662. Total estimated: 5,857,537. The project fell short by 81.7%.",
        0.0,
        "pred has wrong summary percentage",
    ),
    # Multi-% gold — last one wins
    (
        "PDD→MR: 54% retained, End-to-end: 37% of estimate.",
        "PDD→MR: 54% retained | MR→VR: 80% retained | End-to-end: 37% of PDD estimate.",
        1.0,
        "pred matches last % (end-to-end 37%)",
    ),
]


CATEGORICAL_TEST_CASES = [
    # (pred, gold, vocab_key, expected_score, description)
    # T2e trend
    ("The trend is stable.", "Trend: stable. Reductions by period...", "t2e_trend", 1.0, "exact stable"),
    ("Increasing.", "Trend: stable. Reductions by period...", "t2e_trend", 0.0, "real classification error"),
    ("The emissions are flat.", "Trend: stable.", "t2e_trend", 1.0, "flat → stable synonym"),
    ("Emissions grew over time.", "Trend: increasing.", "t2e_trend", 1.0, "grew → increasing"),
    ("Emissions declining.", "Trend: decreasing.", "t2e_trend", 1.0, "declining → decreasing"),
    # T2a direction
    ("The project exceeded estimates.", "The project exceeded estimates by 15.0%.", "t2a_direction", 1.0, "exceeded"),
    ("Missed the target.", "The project fell short of estimates by 20%.", "t2a_direction", 1.0, "missed → fell short"),
    ("Underperformed.", "The project fell short of estimates by 20%.", "t2a_direction", 1.0, "underperformed → fell short"),
    # T2a perf class — longest-first matching is critical
    ("severely underperforming", "The project is severely underperforming with delivery 0.2", "t2a_perf_class", 1.0,
     "severely underperforming exact"),
    ("the project underperformed", "The project is severely underperforming with delivery 0.2", "t2a_perf_class", 0.0,
     "severely ≠ plain underperforming"),
    ("on target", "The project is performing within expected range with ratio 0.95", "t2a_perf_class", 1.0,
     "on-target → within expected"),
    # T2c consistency
    ("Adjustments are consistent", "Consistent (all <10%)", "t2c_consistency", 1.0, "consistent"),
    ("Very inconsistent", "Variable adjustments detected", "t2c_consistency", 1.0, "inconsistent → variable"),
]

BOOLEAN_TEST_CASES = [
    # (pred, gold, expected_score, description)
    ("Yes", "Yes", 1.0, "exact yes"),
    ("No", "No", 1.0, "exact no"),
    ("No, the total verified ...", "No", 1.0, "COMMA BUG FIX — pred starts with No,"),
    ("Yes, project GS1001 achieved ...", "Yes", 1.0, "COMMA BUG FIX — pred starts with Yes,"),
    ("no.", "No", 1.0, "period after"),
    ("The answer is yes", "Yes", 1.0, "embedded yes"),
    ("Yes", "No", 0.0, "opposite"),
    ("No", "Yes", 0.0, "opposite"),
    ("Maybe", "Yes", 0.0, "no signal"),
]


def run_self_tests() -> int:
    """Run inline unit tests. Returns number of failures."""
    failures = 0

    print("=" * 70)
    print("score_numeric_normalized — unit tests")
    print("=" * 70)
    for pred, gold, expected, desc in NUMERIC_TEST_CASES:
        result = score_numeric_normalized(pred, gold)
        actual = result["score"]
        status = "✓" if actual == expected else "✗ FAIL"
        if actual != expected:
            failures += 1
        print(f"  {status} pred={pred!r:30s} gold={gold!r:15s} → {actual} "
              f"(expected {expected}) | {desc}")
        if actual != expected:
            print(f"         detail: {result}")

    print()
    print("=" * 70)
    print("score_categorical — unit tests")
    print("=" * 70)
    for pred, gold, vocab_key, expected, desc in CATEGORICAL_TEST_CASES:
        result = score_categorical(pred, gold, vocab_key)
        actual = result["score"]
        status = "✓" if actual == expected else "✗ FAIL"
        if actual != expected:
            failures += 1
        print(f"  {status} vocab={vocab_key:20s} pred={pred!r:45s} → {actual} "
              f"(expected {expected}) | {desc}")
        if actual != expected:
            print(f"         detail: {result}")

    print()
    print("=" * 70)
    print("score_boolean_robust — unit tests")
    print("=" * 70)
    for pred, gold, expected, desc in BOOLEAN_TEST_CASES:
        actual = score_boolean_robust(pred, gold)
        status = "✓" if actual == expected else "✗ FAIL"
        if actual != expected:
            failures += 1
        print(f"  {status} pred={pred!r:50s} gold={gold!r:5s} → {actual} "
              f"(expected {expected}) | {desc}")

    print()
    if failures:
        print(f"FAILED: {failures} test(s)")
    else:
        print("All tests passed.")
    return failures


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--self-test", action="store_true", help="Run inline unit tests")
    args = ap.parse_args()

    if args.self_test:
        sys.exit(run_self_tests())

    print("Usage: python score_t2.py --self-test")
