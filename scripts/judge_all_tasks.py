#!/usr/bin/env python3
"""Opus 4.7 LLM-judge across ALL tasks (T1/T2/T3) for every evaluation run.

Walks baseline_results/*.json, applies Claude Opus 4.7 semantic judge to every
prediction, and writes judge scores back into each file (adds `llm_judge`
field to per_qa_results and aggregates).

Usage:
    cd backend
    python scripts/judge_all_tasks.py                   # all files, all tasks
    python scripts/judge_all_tasks.py --files v3_*.json  # only v3 runs
    python scripts/judge_all_tasks.py --tasks T2,T3     # only specific tasks
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from statistics import mean

SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
CARBONBENCH_DIR = BACKEND_DIR / "carbonbench"
RESULTS_DIR = CARBONBENCH_DIR / "baseline_results"

sys.path.insert(0, str(SCRIPT_DIR))

try:
    from dotenv import load_dotenv
    load_dotenv(BACKEND_DIR.parent / ".env")
except ImportError:
    pass

from score_t2 import _call_anthropic_judge  # noqa: E402

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("judge-all")


JUDGE_MODEL = "claude-opus-4-7"


def judge_file(
    path: Path,
    task_filter: set[str],
    max_workers: int = 6,
    skip_if_present: bool = True,
) -> dict:
    """Judge all predictions in a single result file."""
    logger.info("Loading %s", path.name)
    with open(path) as f:
        data = json.load(f)

    rows = data.get("per_qa_results", [])
    if not rows:
        return {"method": path.stem, "n_total": 0, "n_judged": 0, "cost": 0}

    # Filter rows to judge
    to_judge: list[int] = []
    for i, r in enumerate(rows):
        if r.get("task") not in task_filter:
            continue
        if skip_if_present and r.get("scores", {}).get("llm_judge") is not None:
            continue
        if not r.get("predicted_answer") and not r.get("gold_answer"):
            continue
        to_judge.append(i)

    logger.info("  %d/%d items to judge (task_filter=%s)",
                len(to_judge), len(rows), sorted(task_filter))

    if not to_judge:
        return {"method": path.stem, "n_total": len(rows), "n_judged": 0, "cost": 0}

    def _run(idx: int):
        r = rows[idx]
        score, itok, otok = _call_anthropic_judge(
            question=r.get("question", ""),
            gold=r.get("gold_answer", ""),
            predicted=r.get("predicted_answer", ""),
            model=JUDGE_MODEL,
        )
        return idx, score, itok, otok

    total_in = 0
    total_out = 0
    judged = 0

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        futures = [pool.submit(_run, i) for i in to_judge]
        for f in as_completed(futures):
            idx, score, itok, otok = f.result()
            rows[idx].setdefault("scores", {})["llm_judge"] = score
            total_in += itok
            total_out += otok
            judged += 1
            if judged % 100 == 0:
                logger.info("    progress %d/%d", judged, len(to_judge))

    # Compute aggregated llm_judge per task
    from collections import defaultdict
    by_task: dict[str, list[float]] = defaultdict(list)
    for r in rows:
        task = r.get("task")
        sc = r.get("scores", {}).get("llm_judge")
        if sc is not None:
            by_task[task].append(sc)

    # Write back aggregated
    agg_by_task = data.get("aggregated", {}).get("by_task", {})
    for task, scores in by_task.items():
        if task not in agg_by_task:
            agg_by_task[task] = {}
        agg_by_task[task]["llm_judge"] = round(mean(scores), 4)
        agg_by_task[task]["llm_judge_n"] = len(scores)
    data["aggregated"]["by_task"] = agg_by_task

    # Overall llm_judge
    all_scores = [r.get("scores", {}).get("llm_judge") for r in rows]
    all_scores = [s for s in all_scores if s is not None]
    if all_scores:
        data["aggregated"].setdefault("overall", {})["llm_judge"] = round(mean(all_scores), 4)
        data["aggregated"]["overall"]["llm_judge_n"] = len(all_scores)

    # Save back
    with open(path, "w") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)

    # Opus 4.7 pricing
    cost = total_in * 0.000015 + total_out * 0.000075
    logger.info("  wrote %s — judged=%d, in=%d, out=%d, cost=$%.3f",
                path.name, judged, total_in, total_out, cost)

    return {
        "method": path.stem,
        "n_total": len(rows),
        "n_judged": judged,
        "cost": cost,
        "by_task": {t: round(mean(s), 4) for t, s in by_task.items()},
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--files", nargs="*", help="Filename globs to process (default: all *.json)")
    ap.add_argument("--tasks", type=str, default="T1,T2,T3", help="Comma-sep task filter")
    ap.add_argument("--force", action="store_true", help="Re-judge even if llm_judge already present")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()

    task_filter = set(args.tasks.split(","))

    if args.files:
        paths = []
        for pattern in args.files:
            if "*" in pattern:
                paths.extend(RESULTS_DIR.glob(pattern))
            else:
                paths.append(RESULTS_DIR / pattern)
    else:
        paths = sorted(RESULTS_DIR.glob("*.json"))

    logger.info("Processing %d files; tasks=%s; force=%s", len(paths), task_filter, args.force)

    total_cost = 0
    summary_rows = []
    for path in paths:
        if not path.exists():
            logger.warning("Missing: %s", path)
            continue
        result = judge_file(path, task_filter, max_workers=args.workers,
                             skip_if_present=not args.force)
        total_cost += result["cost"]
        summary_rows.append(result)

    logger.info("=" * 70)
    logger.info("SUMMARY — total cost: $%.2f", total_cost)
    for row in summary_rows:
        if row.get("by_task"):
            task_str = ", ".join(f"{t}={s:.3f}" for t, s in sorted(row["by_task"].items()))
            logger.info("  %s: judged=%d (%s)", row["method"], row["n_judged"], task_str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
