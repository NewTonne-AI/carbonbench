"""
Evaluate MRRegexParser accuracy against Sonnet-parsed kg_monitored_reductions.

For each project that has both cached MR documents and Sonnet-parsed records,
runs MRRegexParser and compares the 4 key emission fields field-by-field.

Usage:
    python scripts/evaluate_parser_accuracy.py                # Full comparison report
    python scripts/evaluate_parser_accuracy.py --verbose      # Show per-project details
"""
import asyncio
import argparse
import json
import logging
import sys
from pathlib import Path
from typing import Any, Optional

sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent.parent.parent / ".env")

from sqlalchemy import text
from app.core.database import AsyncSessionLocal
from app.parsing.mr_regex_parser import MRRegexParser

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)

# The 4 key emission fields
EMISSION_FIELDS = [
    ("baseline_emissions", "actual_baseline_emissions"),
    ("project_emissions", "actual_project_emissions"),
    ("leakage_emissions", "actual_leakage"),
    ("net_emission_reductions", "actual_net_reductions"),
]


async def load_sonnet_records() -> dict[str, list[dict]]:
    """Load all Sonnet-parsed MR records, keyed by gs_id."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(text("""
            SELECT project_gs_id, period_start, period_end,
                   monitoring_period_label,
                   actual_baseline_emissions, actual_project_emissions,
                   actual_leakage, actual_net_reductions
            FROM kg_monitored_reductions
            ORDER BY project_gs_id, period_start
        """))
        rows = result.fetchall()

    by_project: dict[str, list[dict]] = {}
    for row in rows:
        gs_id = row[0]
        record = {
            "project_gs_id": row[0],
            "period_start": row[1],
            "period_end": row[2],
            "monitoring_period_label": row[3],
            "actual_baseline_emissions": float(row[4]) if row[4] is not None else None,
            "actual_project_emissions": float(row[5]) if row[5] is not None else None,
            "actual_leakage": float(row[6]) if row[6] is not None else None,
            "actual_net_reductions": float(row[7]) if row[7] is not None else None,
        }
        by_project.setdefault(gs_id, []).append(record)

    return by_project


async def load_cached_mrs() -> dict[str, list[dict]]:
    """Load all cached MR documents, keyed by gs_id."""
    async with AsyncSessionLocal() as db:
        result = await db.execute(text("""
            SELECT gs_id, document_path, full_text, all_tables
            FROM kg_document_cache
            WHERE document_type = 'MR'
               OR LOWER(document_path) LIKE '%monitoring%'
            ORDER BY gs_id, document_path
        """))
        rows = result.fetchall()

    by_project: dict[str, list[dict]] = {}
    for row in rows:
        gs_id, doc_path, full_text, all_tables = row

        if isinstance(all_tables, str):
            try:
                all_tables = json.loads(all_tables)
            except (json.JSONDecodeError, TypeError):
                all_tables = []
        if all_tables is None:
            all_tables = []

        doc = {
            "gs_id": gs_id,
            "document_path": doc_path or "",
            "full_text": full_text or "",
            "all_tables": all_tables,
        }
        by_project.setdefault(gs_id, []).append(doc)

    return by_project


def values_match(sonnet_val: Optional[float], regex_val: Optional[float], tolerance: float = 0.01) -> bool:
    """Check if two values match within tolerance (1% by default)."""
    if sonnet_val is None or regex_val is None:
        return False
    if sonnet_val == 0 and regex_val == 0:
        return True
    if sonnet_val == 0:
        return abs(regex_val) < 1.0  # close enough to zero
    return abs(regex_val - sonnet_val) / abs(sonnet_val) <= tolerance


async def main():
    parser = argparse.ArgumentParser(
        description="Evaluate MRRegexParser accuracy vs Sonnet"
    )
    parser.add_argument(
        "--verbose", action="store_true", help="Show per-project comparison details"
    )
    args = parser.parse_args()

    # Load data
    logger.info("Loading Sonnet-parsed records from kg_monitored_reductions...")
    sonnet_by_project = await load_sonnet_records()
    total_sonnet = sum(len(v) for v in sonnet_by_project.values())
    logger.info(f"  {total_sonnet} records across {len(sonnet_by_project)} projects")

    logger.info("Loading cached MR documents from kg_document_cache...")
    cache_by_project = await load_cached_mrs()
    total_cache = sum(len(v) for v in cache_by_project.values())
    logger.info(f"  {total_cache} documents across {len(cache_by_project)} projects")

    # Find overlapping projects
    overlap_projects = sorted(
        set(sonnet_by_project.keys()) & set(cache_by_project.keys())
    )
    logger.info(f"  {len(overlap_projects)} projects with both Sonnet records and cached docs")

    # Run regex parser and compare
    field_stats: dict[str, dict[str, int]] = {}
    for regex_field, _ in EMISSION_FIELDS:
        field_stats[regex_field] = {
            "sonnet_non_null": 0,
            "regex_non_null": 0,
            "exact_match": 0,
            "regex_fills_null": 0,
            "regex_null_sonnet_has": 0,
            "disagree": 0,
            "both_null": 0,
        }

    total_compared = 0
    disagree_details: list[dict] = []

    for gs_id in overlap_projects:
        sonnet_records = sonnet_by_project[gs_id]
        cache_docs = cache_by_project[gs_id]

        # Parse all cached docs for this project
        regex_results = []
        for doc in cache_docs:
            try:
                p = MRRegexParser(
                    full_text=doc["full_text"],
                    all_tables=doc["all_tables"],
                    gs_id=doc["gs_id"],
                    filename=doc["document_path"],
                )
                flat = p.parse_flat()
                regex_results.append(flat)
            except Exception as e:
                logger.warning(f"  Error parsing {gs_id} ({doc['document_path']}): {e}")

        if not regex_results:
            continue

        # Compare: match records by index (simplification)
        for i, sonnet_rec in enumerate(sonnet_records):
            if i >= len(regex_results):
                break

            regex_flat = regex_results[i]
            total_compared += 1

            for regex_field, db_field in EMISSION_FIELDS:
                sonnet_val = sonnet_rec.get(db_field)
                regex_val = regex_flat.get(regex_field)
                stats = field_stats[regex_field]

                if sonnet_val is not None:
                    stats["sonnet_non_null"] += 1
                if regex_val is not None:
                    stats["regex_non_null"] += 1

                if sonnet_val is None and regex_val is None:
                    stats["both_null"] += 1
                elif sonnet_val is None and regex_val is not None:
                    stats["regex_fills_null"] += 1
                elif sonnet_val is not None and regex_val is None:
                    stats["regex_null_sonnet_has"] += 1
                elif values_match(sonnet_val, regex_val):
                    stats["exact_match"] += 1
                else:
                    stats["disagree"] += 1
                    if sonnet_val and sonnet_val != 0:
                        pct = (regex_val - sonnet_val) / abs(sonnet_val) * 100
                    else:
                        pct = float("inf")
                    disagree_details.append({
                        "gs_id": gs_id,
                        "field": regex_field,
                        "sonnet": sonnet_val,
                        "regex": regex_val,
                        "pct_diff": pct,
                    })

            if args.verbose:
                for regex_field, db_field in EMISSION_FIELDS:
                    sv = sonnet_rec.get(db_field)
                    rv = regex_flat.get(regex_field)
                    match_icon = (
                        "  " if (sv is None and rv is None)
                        else "OK" if values_match(sv, rv)
                        else "++" if (sv is None and rv is not None)
                        else "--" if (sv is not None and rv is None)
                        else "XX"
                    )
                    sv_str = f"{sv:>14,.0f}" if sv is not None else "          NULL"
                    rv_str = f"{rv:>14,.0f}" if rv is not None else "          NULL"
                    if match_icon in ("XX", "++"):
                        print(
                            f"  [{match_icon}] {gs_id} {regex_field:<28} "
                            f"sonnet={sv_str}  regex={rv_str}"
                        )

    # === Print Report ===
    print(f"\n{'='*80}")
    print(f"  Parser Accuracy Report  ({total_compared} MR records compared)")
    print(f"{'='*80}")
    print(
        f"{'Field':<28} {'Sonnet':>7} {'Regex':>7} {'Match':>7} "
        f"{'Regex>Son':>9} {'Son>Regex':>9} {'Disagree':>9}"
    )
    print("-" * 80)

    for regex_field, _ in EMISSION_FIELDS:
        s = field_stats[regex_field]
        print(
            f"{regex_field:<28} {s['sonnet_non_null']:>7} {s['regex_non_null']:>7} "
            f"{s['exact_match']:>7} {s['regex_fills_null']:>9} "
            f"{s['regex_null_sonnet_has']:>9} {s['disagree']:>9}"
        )

    print("-" * 80)

    # Summary statistics
    total_sonnet_vals = sum(s["sonnet_non_null"] for s in field_stats.values())
    total_regex_vals = sum(s["regex_non_null"] for s in field_stats.values())
    total_matches = sum(s["exact_match"] for s in field_stats.values())
    total_fills = sum(s["regex_fills_null"] for s in field_stats.values())
    total_misses = sum(s["regex_null_sonnet_has"] for s in field_stats.values())
    total_disagrees = sum(s["disagree"] for s in field_stats.values())

    print(f"\nTotals across all fields:")
    print(f"  Sonnet non-null:   {total_sonnet_vals}")
    print(f"  Regex non-null:    {total_regex_vals}")
    print(f"  Exact matches:     {total_matches} ({total_matches/total_sonnet_vals*100:.1f}% of Sonnet)" if total_sonnet_vals else "  Exact matches: 0")
    print(f"  Regex fills NULL:  {total_fills} (regex found value where Sonnet had NULL)")
    print(f"  Regex misses:      {total_misses} (Sonnet had value but regex got NULL)")
    print(f"  Disagreements:     {total_disagrees} (both have values, differ >1%)")

    # Overall accuracy
    if total_sonnet_vals > 0:
        accuracy = total_matches / total_sonnet_vals * 100
        coverage = total_regex_vals / (total_compared * 4) * 100 if total_compared else 0
        print(f"\n  Accuracy (match/sonnet):  {accuracy:.1f}%")
        print(f"  Regex coverage:          {coverage:.1f}%")

    # Print disagreement details
    if disagree_details:
        # Sort by absolute pct_diff descending
        disagree_details.sort(key=lambda x: abs(x["pct_diff"]) if x["pct_diff"] != float("inf") else 1e9, reverse=True)
        n_show = min(30, len(disagree_details))
        print(f"\n--- Top {n_show} Disagreements (sorted by |diff|) ---")
        print(f"{'GS ID':<12} {'Field':<28} {'Sonnet':>14} {'Regex':>14} {'Diff%':>8}")
        print("-" * 80)
        for d in disagree_details[:n_show]:
            sv_str = f"{d['sonnet']:>14,.0f}" if d["sonnet"] is not None else "          NULL"
            rv_str = f"{d['regex']:>14,.0f}" if d["regex"] is not None else "          NULL"
            pct_str = f"{d['pct_diff']:>+7.1f}%" if d["pct_diff"] != float("inf") else "    inf%"
            print(f"{d['gs_id']:<12} {d['field']:<28} {sv_str} {rv_str} {pct_str}")


if __name__ == "__main__":
    asyncio.run(main())
