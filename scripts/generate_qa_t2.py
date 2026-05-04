#!/usr/bin/env python3
"""
Generate T2 (Cross-Document Consistency) QA pairs.

Tests whether an LLM can reason across PDD, MR, VR, and Issuance documents
to identify deviations, trends, and consistency issues.

Sub-tasks:
  T2a: PDD ex-ante estimate vs MR actual (95 projects)
  T2b: MR actual vs Issuance quantity (sample 50)
  T2c: MR monitored vs VR verified (89 projects)
  T2d: Full 4-stage chain analysis (21 projects)

Usage:
    python scripts/generate_qa_t2.py --dry-run
    python scripts/generate_qa_t2.py
"""
import argparse
import asyncio
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

db_url = os.getenv("DATABASE_URL", "").replace("postgresql://", "postgresql+asyncpg://")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "carbonbench"


def make_qa(qa_id, question, answer, gs_id, *, subtask="T2a", answer_type="reasoning",
            difficulty="medium", source_docs=None):
    return {
        "id": qa_id,
        "task": "T2",
        "subtask": subtask,
        "difficulty": difficulty,
        "question": question,
        "answer": str(answer),
        "answer_type": answer_type,
        "project_gs_id": gs_id,
        "source_documents": source_docs or ["PDD", "MR"],
        "source_section": "",
        "source_table": "",
        "source_field": "",
    }


async def generate_t2a(conn) -> list[dict]:
    """T2a: PDD ex-ante estimate vs MR actual net reductions.

    PDD estimates are future projections, MR actuals are past measurements.
    Years rarely overlap, so we compare totals and annual averages.
    """
    from sqlalchemy import text

    # Get PDD ex-ante aggregates per project
    r = await conn.execute(text("""
        SELECT d.gs_id,
               SUM(e.net_benefit) as total_est,
               AVG(e.net_benefit) as avg_annual_est,
               COUNT(*) as n_years
        FROM pdd_v15_ex_ante_estimates e
        JOIN pdd_v15_documents d ON e.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
          AND e.net_benefit IS NOT NULL AND e.net_benefit > 0
        GROUP BY d.gs_id
    """))
    pdd_data = {}
    for gs_id, total, avg, n in r.fetchall():
        pdd_data[gs_id] = {"total": float(total), "avg": float(avg), "n_years": int(n)}

    # Get MR actual aggregates per project
    r = await conn.execute(text("""
        SELECT project_gs_id,
               SUM(actual_net_reductions) as total_act,
               AVG(actual_net_reductions) as avg_annual_act,
               COUNT(*) as n_periods,
               MIN(EXTRACT(YEAR FROM period_start)::int) as first_year,
               MAX(EXTRACT(YEAR FROM period_start)::int) as last_year
        FROM kg_monitored_reductions
        WHERE actual_net_reductions IS NOT NULL AND actual_net_reductions > 0
          AND period_start IS NOT NULL
        GROUP BY project_gs_id
    """))
    mr_data = {}
    for gs_id, total, avg, n, first, last in r.fetchall():
        mr_data[gs_id] = {"total": float(total), "avg": float(avg),
                          "n_periods": int(n), "first": first, "last": last}

    qa_pairs = []
    overlap = sorted(set(pdd_data.keys()) & set(mr_data.keys()))

    for gs_id in overlap:
        pdd = pdd_data[gs_id]
        mr = mr_data[gs_id]

        # Total comparison
        if pdd["total"] > 0:
            ratio = mr["total"] / pdd["total"]
            dev = (ratio - 1) * 100
            direction = "exceeded" if dev > 0 else "fell short of"
            qa_pairs.append(make_qa(
                qa_id=f"t2a_{gs_id}_total",
                question=f"How does the total actual monitored emission reduction for project {gs_id} compare to the total PDD ex-ante estimate?",
                answer=f"Total actual (MR): {mr['total']:,.0f} tCO2e across {mr['n_periods']} monitoring periods. Total estimated (PDD): {pdd['total']:,.0f} tCO2e across {pdd['n_years']} crediting years. The project {direction} estimates by {abs(dev):.1f}%.",
                gs_id=gs_id,
                subtask="T2a",
                difficulty="medium",
                source_docs=["PDD", "MR"],
            ))

        # Annual average comparison
        if pdd["avg"] > 0:
            avg_ratio = mr["avg"] / pdd["avg"]
            qa_pairs.append(make_qa(
                qa_id=f"t2a_{gs_id}_avg_annual",
                question=f"What is the average annual emission reduction for project {gs_id} compared to the PDD estimate?",
                answer=f"Average annual actual: {mr['avg']:,.0f} tCO2e/year ({mr['n_periods']} periods, {mr['first']}-{mr['last']}). Average annual estimate: {pdd['avg']:,.0f} tCO2e/year. Ratio: {avg_ratio:.2f}.",
                gs_id=gs_id,
                subtask="T2a",
                difficulty="hard",
                source_docs=["PDD", "MR"],
            ))

        # Performance classification
        if pdd["total"] > 0:
            ratio = mr["total"] / pdd["total"]
            if ratio >= 1.2:
                perf = "significantly overperforming"
            elif ratio >= 0.8:
                perf = "performing within expected range"
            elif ratio >= 0.5:
                perf = "underperforming"
            else:
                perf = "severely underperforming"
            qa_pairs.append(make_qa(
                qa_id=f"t2a_{gs_id}_perf_class",
                question=f"Based on the PDD estimate and monitoring report data, is project {gs_id} overperforming, on-target, or underperforming?",
                answer=f"The project is {perf} with a delivery ratio of {ratio:.2f} (actual/estimated).",
                gs_id=gs_id,
                subtask="T2a",
                difficulty="medium",
                source_docs=["PDD", "MR"],
            ))

    return qa_pairs


async def generate_t2b(conn) -> list[dict]:
    """T2b: MR actual net reductions vs issued credit quantity."""
    from sqlalchemy import text

    # Get MR actual by year
    r = await conn.execute(text("""
        SELECT project_gs_id,
               EXTRACT(YEAR FROM period_start)::int as year,
               actual_net_reductions
        FROM kg_monitored_reductions
        WHERE actual_net_reductions IS NOT NULL AND actual_net_reductions > 0
        ORDER BY project_gs_id, period_start
    """))
    mr_data = defaultdict(dict)
    for gs_id, year, net in r.fetchall():
        if year:
            mr_data[gs_id][year] = float(net)

    # Get issuances by vintage year
    r = await conn.execute(text("""
        SELECT gs_id, vintage::int as v_year, SUM(quantity) as total_qty
        FROM issuances
        WHERE quantity > 0 AND vintage IS NOT NULL AND vintage ~ '^\d{4}$'
        GROUP BY gs_id, v_year
        ORDER BY gs_id, v_year
    """))
    iss_data = defaultdict(dict)
    for gs_id, year, qty in r.fetchall():
        if year:
            iss_data[gs_id][int(year)] = float(qty)

    qa_pairs = []
    overlap = sorted(set(mr_data.keys()) & set(iss_data.keys()))

    # Sample up to 150 projects
    import random
    random.seed(42)
    sampled = random.sample(overlap, min(150, len(overlap)))

    for gs_id in sampled:
        mr = mr_data[gs_id]
        iss = iss_data[gs_id]
        common = sorted(set(mr.keys()) & set(iss.keys()))

        if not common:
            continue

        # Buffer deduction question
        for year in common[:2]:
            mr_val = mr[year]
            iss_val = iss[year]
            if mr_val == 0:
                continue
            buffer_pct = ((mr_val - iss_val) / mr_val) * 100

            qa_pairs.append(make_qa(
                qa_id=f"t2b_{gs_id}_y{year}_buffer",
                question=f"For project {gs_id} in vintage year {year}, what is the difference between the monitored net reduction and the issued credit quantity?",
                answer=f"Monitored: {mr_val:,.0f} tCO2e, Issued: {iss_val:,.0f} tCO2e. Difference: {mr_val-iss_val:,.0f} tCO2e ({buffer_pct:.1f}% buffer/adjustment).",
                gs_id=gs_id,
                subtask="T2b",
                difficulty="medium",
                source_docs=["MR", "Issuance"],
            ))

        # Total comparison
        total_mr = sum(mr[y] for y in common)
        total_iss = sum(iss[y] for y in common)
        if total_mr > 0:
            qa_pairs.append(make_qa(
                qa_id=f"t2b_{gs_id}_total",
                question=f"What is the total issuance rate for project {gs_id} (total credits issued / total monitored reductions)?",
                answer=f"Issuance rate: {total_iss/total_mr:.2%}. Total monitored: {total_mr:,.0f} tCO2e, Total issued: {total_iss:,.0f} credits.",
                gs_id=gs_id,
                subtask="T2b",
                answer_type="numeric",
                difficulty="medium",
                source_docs=["MR", "Issuance"],
            ))

    return qa_pairs


def _extract_period_number(label: str) -> int | None:
    """Extract period number from labels like '3rd monitoring period' or '5th verification period'."""
    import re
    if not label or label == 'None':
        return None
    m = re.search(r'(\d+)', label)
    return int(m.group(1)) if m else None


async def generate_t2c(conn) -> list[dict]:
    """T2c: MR monitored vs VR verified reductions.

    Matching strategy (in priority order):
    1. FK link (monitored_reduction_id) — most accurate
    2. Period number matching — "Nth monitoring period" ↔ "Nth verification period"
    3. Project-level total comparison — fallback for unmatched records
    """
    from sqlalchemy import text

    # ── Load all MR records ──
    r = await conn.execute(text("""
        SELECT id, project_gs_id, monitoring_period_label,
               EXTRACT(YEAR FROM period_start)::int as year,
               actual_net_reductions
        FROM kg_monitored_reductions
        WHERE actual_net_reductions IS NOT NULL AND actual_net_reductions > 0
        ORDER BY project_gs_id, period_start NULLS LAST
    """))
    mr_by_project = defaultdict(list)
    mr_by_id = {}
    for mid, gs_id, label, year, net in r.fetchall():
        rec = {"id": mid, "label": label, "year": year, "net": float(net),
               "period_num": _extract_period_number(label)}
        mr_by_project[gs_id].append(rec)
        mr_by_id[mid] = rec

    # ── Load all VR records ──
    r = await conn.execute(text("""
        SELECT id, project_gs_id, verification_period_label,
               verified_net_reductions, monitored_reduction_id
        FROM kg_verified_reductions
        WHERE verified_net_reductions IS NOT NULL AND verified_net_reductions > 0
        ORDER BY project_gs_id
    """))
    vr_by_project = defaultdict(list)
    for vid, gs_id, label, net, mr_fk in r.fetchall():
        vr_by_project[gs_id].append({
            "id": vid, "label": label, "net": float(net),
            "mr_fk": mr_fk, "period_num": _extract_period_number(label),
        })

    # ── Match MR ↔ VR per project ──
    qa_pairs = []
    overlap_projects = sorted(set(mr_by_project.keys()) & set(vr_by_project.keys()))

    for gs_id in overlap_projects:
        mrs = mr_by_project[gs_id]
        vrs = vr_by_project[gs_id]
        matched_pairs = []

        # Strategy 1: FK link
        vr_matched_ids = set()
        mr_matched_ids = set()
        for vr in vrs:
            if vr["mr_fk"] and vr["mr_fk"] in mr_by_id:
                mr = mr_by_id[vr["mr_fk"]]
                matched_pairs.append({"mr": mr["net"], "vr": vr["net"],
                                      "period": mr.get("year") or vr.get("period_num") or "?",
                                      "match_type": "FK"})
                vr_matched_ids.add(vr["id"])
                mr_matched_ids.add(vr["mr_fk"])

        # Strategy 2: Period number matching (unmatched only)
        unmatched_mrs = {m["period_num"]: m for m in mrs
                         if m["id"] not in mr_matched_ids and m["period_num"] is not None}
        for vr in vrs:
            if vr["id"] in vr_matched_ids or vr["period_num"] is None:
                continue
            if vr["period_num"] in unmatched_mrs:
                mr = unmatched_mrs[vr["period_num"]]
                matched_pairs.append({"mr": mr["net"], "vr": vr["net"],
                                      "period": f"period {vr['period_num']}",
                                      "match_type": "period_num"})
                vr_matched_ids.add(vr["id"])
                mr_matched_ids.add(mr["id"])

        # Strategy 3: Project-level total (always generate)
        total_mr = sum(m["net"] for m in mrs)
        total_vr = sum(v["net"] for v in vrs)

        # ── Generate QA from matched pairs ──
        for pair in matched_pairs[:3]:
            if pair["mr"] == 0:
                continue
            adj = pair["vr"] - pair["mr"]
            adj_pct = (adj / pair["mr"]) * 100

            qa_pairs.append(make_qa(
                qa_id=f"t2c_{gs_id}_p{pair['period']}_adj",
                question=f"For project {gs_id} in {pair['period']}, did the verification body adjust the monitored emission reductions? If so, by how much?",
                answer=f"Monitored (MR): {pair['mr']:,.0f} tCO2e, Verified (VR): {pair['vr']:,.0f} tCO2e. Adjustment: {adj:+,.0f} tCO2e ({adj_pct:+.1f}%).",
                gs_id=gs_id,
                subtask="T2c",
                difficulty="hard",
                source_docs=["MR", "VR"],
            ))

        # ── Project-level total comparison ──
        if total_mr > 0 and total_vr > 0:
            total_adj = total_vr - total_mr
            total_adj_pct = (total_adj / total_mr) * 100
            qa_pairs.append(make_qa(
                qa_id=f"t2c_{gs_id}_total",
                question=f"What is the overall verification adjustment for project {gs_id}? Compare total monitored vs total verified reductions.",
                answer=f"Total monitored (MR): {total_mr:,.0f} tCO2e ({len(mrs)} periods). Total verified (VR): {total_vr:,.0f} tCO2e ({len(vrs)} periods). Overall adjustment: {total_adj:+,.0f} tCO2e ({total_adj_pct:+.1f}%).",
                gs_id=gs_id,
                subtask="T2c",
                difficulty="medium",
                source_docs=["MR", "VR"],
            ))

        # ── Consistency question ──
        if len(matched_pairs) >= 2:
            adjustments = [(p["vr"] - p["mr"]) / p["mr"] * 100 for p in matched_pairs if p["mr"] != 0]
            if adjustments:
                avg_adj = sum(adjustments) / len(adjustments)
                consistent = all(abs(a) < 10 for a in adjustments)
                qa_pairs.append(make_qa(
                    qa_id=f"t2c_{gs_id}_consistency",
                    question=f"Is the verification body consistently adjusting the monitored reductions for project {gs_id} across periods?",
                    answer=f"Average adjustment: {avg_adj:+.1f}% across {len(adjustments)} matched periods. {'Consistent (all <10%)' if consistent else 'Variable adjustments detected'}.",
                    gs_id=gs_id,
                    subtask="T2c",
                    difficulty="hard",
                    source_docs=["MR", "VR"],
                ))

    return qa_pairs


async def generate_t2d(conn) -> list[dict]:
    """T2d: Full 4-stage chain analysis (PDD → MR → VR → Issuance)."""
    from sqlalchemy import text

    # Get all 21 full-chain projects
    r = await conn.execute(text("""
        SELECT DISTINCT p.gs_id
        FROM pdd_v15_documents p
        JOIN kg_monitored_reductions m ON p.gs_id = m.project_gs_id
        JOIN kg_verified_reductions v ON p.gs_id = v.project_gs_id
        JOIN issuances i ON p.gs_id = i.gs_id AND i.quantity > 0
        WHERE p.parsing_status = 'completed'
          AND m.actual_net_reductions IS NOT NULL
          AND v.verified_net_reductions IS NOT NULL
    """))
    full_chain_projects = [row[0] for row in r.fetchall()]

    qa_pairs = []

    for gs_id in full_chain_projects:
        # Get PDD ex-ante
        r = await conn.execute(text("""
            SELECT e.year, e.net_benefit
            FROM pdd_v15_ex_ante_estimates e
            JOIN pdd_v15_documents d ON e.pdd_document_id = d.id
            WHERE d.gs_id = :gs_id AND e.net_benefit IS NOT NULL
            ORDER BY e.year
        """), {"gs_id": gs_id})
        pdd = {row[0]: float(row[1]) for row in r.fetchall()}

        # Get MR actuals
        r = await conn.execute(text("""
            SELECT EXTRACT(YEAR FROM period_start)::int, actual_net_reductions
            FROM kg_monitored_reductions
            WHERE project_gs_id = :gs_id AND actual_net_reductions IS NOT NULL
            ORDER BY period_start
        """), {"gs_id": gs_id})
        mr = {}
        for year, net in r.fetchall():
            if year:
                mr[year] = float(net)

        # Get VR verified
        r = await conn.execute(text("""
            SELECT verified_net_reductions
            FROM kg_verified_reductions
            WHERE project_gs_id = :gs_id AND verified_net_reductions IS NOT NULL AND verified_net_reductions > 0
        """), {"gs_id": gs_id})
        vr_vals = [float(row[0]) for row in r.fetchall()]

        # Get Issuance totals
        r = await conn.execute(text("""
            SELECT SUM(quantity)
            FROM issuances
            WHERE gs_id = :gs_id AND quantity > 0
        """), {"gs_id": gs_id})
        total_issued = float(r.scalar() or 0)

        # Full chain summary question
        total_pdd = sum(pdd.values()) if pdd else 0
        total_mr = sum(mr.values()) if mr else 0
        total_vr = sum(vr_vals) if vr_vals else 0

        if total_pdd > 0 and total_mr > 0:
            qa_pairs.append(make_qa(
                qa_id=f"t2d_{gs_id}_chain_summary",
                question=f"Summarize the full reduction chain for project {gs_id}: How do the PDD estimates, monitored actuals, verified reductions, and issued credits compare?",
                answer=(
                    f"PDD estimate: {total_pdd:,.0f} tCO2e | "
                    f"MR actual: {total_mr:,.0f} tCO2e ({total_mr/total_pdd:.0%} of estimate) | "
                    f"VR verified: {total_vr:,.0f} tCO2e | "
                    f"Issued: {total_issued:,.0f} credits. "
                    f"Overall delivery rate: {total_issued/total_pdd:.0%} of original estimate."
                ),
                gs_id=gs_id,
                subtask="T2d",
                difficulty="hard",
                source_docs=["PDD", "MR", "VR", "Issuance"],
            ))

        # Attrition question
        if total_pdd > 0 and total_issued > 0:
            attrition = (1 - total_issued / total_pdd) * 100
            qa_pairs.append(make_qa(
                qa_id=f"t2d_{gs_id}_attrition",
                question=f"What is the credit attrition rate for project {gs_id} from PDD estimate to final issuance?",
                answer=f"Attrition: {attrition:.1f}%. From {total_pdd:,.0f} tCO2e estimated to {total_issued:,.0f} credits issued.",
                gs_id=gs_id,
                subtask="T2d",
                answer_type="numeric",
                difficulty="hard",
                source_docs=["PDD", "Issuance"],
            ))

        # Which stage has the largest drop?
        stages = []
        if total_pdd and total_mr:
            stages.append(("PDD→MR", total_pdd, total_mr))
        if total_mr and total_vr:
            stages.append(("MR→VR", total_mr, total_vr))
        if total_vr and total_issued:
            stages.append(("VR→Issuance", total_vr, total_issued))

        if len(stages) >= 2:
            drops = [(name, (b - a) / b * 100) for name, b, a in stages if b > 0]
            if drops:
                largest = max(drops, key=lambda x: abs(x[1]))
                qa_pairs.append(make_qa(
                    qa_id=f"t2d_{gs_id}_bottleneck",
                    question=f"At which stage in the reduction chain does project {gs_id} experience the largest credit loss?",
                    answer=f"Largest loss at {largest[0]}: {abs(largest[1]):.1f}% reduction.",
                    gs_id=gs_id,
                    subtask="T2d",
                    difficulty="hard",
                    source_docs=["PDD", "MR", "VR", "Issuance"],
                ))

        # Stage-by-stage breakdown
        if total_pdd > 0 and total_mr > 0 and total_vr > 0 and total_issued > 0:
            qa_pairs.append(make_qa(
                qa_id=f"t2d_{gs_id}_stage_breakdown",
                question=f"For project {gs_id}, what percentage of the original PDD estimate survives each stage (MR, VR, Issuance)?",
                answer=(
                    f"PDD→MR: {total_mr/total_pdd:.0%} retained | "
                    f"MR→VR: {total_vr/total_mr:.0%} retained | "
                    f"VR→Issued: {total_issued/total_vr:.0%} retained | "
                    f"End-to-end: {total_issued/total_pdd:.0%} of PDD estimate."
                ),
                gs_id=gs_id,
                subtask="T2d",
                difficulty="hard",
                source_docs=["PDD", "MR", "VR", "Issuance"],
            ))

        # Verification vs issuance gap
        if total_vr > 0 and total_issued > 0:
            gap = total_vr - total_issued
            qa_pairs.append(make_qa(
                qa_id=f"t2d_{gs_id}_vr_iss_gap",
                question=f"For project {gs_id}, how many credits were lost between verification and final issuance (buffer pool deduction)?",
                answer=f"Verified: {total_vr:,.0f} tCO2e, Issued: {total_issued:,.0f} credits. Buffer/deduction: {gap:,.0f} tCO2e ({gap/total_vr:.1%} of verified).",
                gs_id=gs_id,
                subtask="T2d",
                difficulty="medium",
                source_docs=["VR", "Issuance"],
            ))

    return qa_pairs


async def generate_t2e(conn) -> list[dict]:
    """T2e: MR-to-MR temporal trend analysis across monitoring periods.

    Tests whether an LLM can identify performance trends across multiple
    monitoring reports from the same project.

    Ordering strategy:
    1. period_start date (if available)
    2. Period number from label ("1st monitoring period" → 1)
    3. created_at timestamp (insertion order as last resort)
    """
    from sqlalchemy import text
    import re
    import random

    r = await conn.execute(text("""
        SELECT project_gs_id,
               monitoring_period_label,
               period_start,
               actual_net_reductions,
               created_at
        FROM kg_monitored_reductions
        WHERE actual_net_reductions IS NOT NULL AND actual_net_reductions > 0
        ORDER BY project_gs_id, period_start NULLS LAST, created_at
    """))

    project_periods = defaultdict(list)
    for gs_id, label, ps, net, ca in r.fetchall():
        # Extract period number from label
        period_num = None
        if label and label != 'None':
            m = re.search(r'(\d+)', label)
            if m:
                period_num = int(m.group(1))

        # Build sort key: (period_start or inf, period_num or inf, created_at)
        sort_key = (
            ps.isoformat() if ps else "9999",
            period_num if period_num is not None else 9999,
            ca.isoformat() if ca else "9999",
        )

        year_label = None
        if ps:
            year_label = str(ps.year)
        elif period_num is not None:
            year_label = f"period {period_num}"

        project_periods[gs_id].append({
            "label": label, "year_label": year_label,
            "net": float(net), "sort_key": sort_key,
            "period_num": period_num,
        })

    # Sort and deduplicate per project
    multi = {}
    for gs_id, periods in project_periods.items():
        periods.sort(key=lambda x: x["sort_key"])

        # Deduplicate by net value (same value = duplicate record)
        seen_nets = set()
        unique = []
        for p in periods:
            net_key = round(p["net"], 0)
            if net_key not in seen_nets:
                seen_nets.add(net_key)
                unique.append(p)

        if len(unique) >= 3:
            multi[gs_id] = unique

    qa_pairs = []
    random.seed(42)
    sampled = random.sample(sorted(multi.keys()), min(150, len(multi)))

    for gs_id in sampled:
        unique = multi[gs_id]
        nets = [p["net"] for p in unique]
        labels = [p["year_label"] or f"#{i+1}" for i, p in enumerate(unique)]

        # Trend classification
        diffs = [nets[i+1] - nets[i] for i in range(len(nets)-1)]
        increasing = sum(1 for d in diffs if d > 0)
        decreasing = sum(1 for d in diffs if d < 0)
        if increasing > decreasing:
            trend = "increasing"
        elif decreasing > increasing:
            trend = "decreasing"
        else:
            trend = "stable"

        # Trend question
        period_str = ', '.join(f'{l}: {n:,.0f}' for l, n in zip(labels, nets))
        qa_pairs.append(make_qa(
            qa_id=f"t2e_{gs_id}_trend",
            question=f"Based on {len(unique)} monitoring reports for project {gs_id}, is the net emission reduction trend increasing, decreasing, or stable?",
            answer=f"Trend: {trend}. Reductions by period: {period_str} tCO2e.",
            gs_id=gs_id,
            subtask="T2e",
            difficulty="medium",
            source_docs=["MR"],
        ))

        # Max/min period
        max_p = max(unique, key=lambda x: x["net"])
        min_p = min(unique, key=lambda x: x["net"])
        if max_p["net"] != min_p["net"]:
            variation = (max_p["net"] - min_p["net"]) / min_p["net"] * 100
            max_label = max_p["year_label"] or "best period"
            min_label = min_p["year_label"] or "worst period"
            qa_pairs.append(make_qa(
                qa_id=f"t2e_{gs_id}_variation",
                question=f"What is the variation in net emission reductions across monitoring periods for project {gs_id}?",
                answer=f"Highest: {max_p['net']:,.0f} tCO2e ({max_label}), Lowest: {min_p['net']:,.0f} tCO2e ({min_label}). Variation: {variation:.0f}%.",
                gs_id=gs_id,
                subtask="T2e",
                answer_type="numeric",
                difficulty="medium",
                source_docs=["MR"],
            ))

    return qa_pairs


async def main(dry_run: bool = False, output_file: str = "qa_t2.jsonl"):
    from sqlalchemy.ext.asyncio import create_async_engine
    engine = create_async_engine(db_url, connect_args={"statement_cache_size": 0})

    async with engine.connect() as conn:
        generators = [
            ("T2a (PDD vs MR)", generate_t2a),
            ("T2b (MR vs Iss)", generate_t2b),
            ("T2c (MR vs VR)", generate_t2c),
            ("T2d (Full chain)", generate_t2d),
            ("T2e (MR trend)", generate_t2e),
        ]

        all_qa = []
        for name, gen_fn in generators:
            qa = await gen_fn(conn)
            print(f"  {name:25s}: {len(qa):>5} QA pairs")
            all_qa.extend(qa)

    await engine.dispose()

    from collections import Counter
    by_sub = Counter(q["subtask"] for q in all_qa)
    by_diff = Counter(q["difficulty"] for q in all_qa)

    print(f"\n{'='*50}")
    print(f"Total T2 QA pairs: {len(all_qa)}")
    print(f"By subtask:   {dict(by_sub)}")
    print(f"By difficulty: {dict(by_diff)}")

    if dry_run:
        print("\n[DRY RUN] No files written.")
        return

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / output_file
    with open(out_path, "w") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    print(f"\nSaved to {out_path}")
    print(f"File size: {out_path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate T2 QA pairs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="qa_t2.jsonl")
    args = parser.parse_args()

    asyncio.run(main(dry_run=args.dry_run, output_file=args.output))
