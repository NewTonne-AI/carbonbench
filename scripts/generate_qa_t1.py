#!/usr/bin/env python3
"""
Generate T1 (Field Extraction) QA pairs from pdd_v15_* tables.

Each QA pair tests whether an LLM can extract a specific field value
from a PDD document. Questions are generated from non-null fields
across 8 sub-tables (305 fields total).

Output: JSON Lines file with HuggingFace-compatible schema.

Usage:
    python scripts/generate_qa_t1.py                    # Generate all
    python scripts/generate_qa_t1.py --dry-run           # Preview counts
    python scripts/generate_qa_t1.py --output qa_t1.jsonl
"""
import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent.parent / ".env")

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

db_url = os.getenv("DATABASE_URL", "").replace("postgresql://", "postgresql+asyncpg://")

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "carbonbench"

# ── Field definitions per table ──────────────────────────────

KEY_INFO_FIELDS = {
    "title": {"label": "project title", "type": "factoid", "difficulty": "easy"},
    "project_developer": {"label": "project developer", "type": "factoid", "difficulty": "easy"},
    "host_country": {"label": "host country", "type": "factoid", "difficulty": "easy"},
    "methodology_applied": {"label": "methodology applied", "type": "factoid", "difficulty": "medium"},
    "scale": {"label": "project scale", "type": "factoid", "difficulty": "easy"},
    "activity_requirements": {"label": "activity requirements", "type": "factoid", "difficulty": "medium"},
    "product_requirements": {"label": "product requirements", "type": "factoid", "difficulty": "medium"},
    "project_cycle": {"label": "project cycle", "type": "factoid", "difficulty": "medium"},
    "first_submission_date": {"label": "first submission date", "type": "factoid", "difficulty": "medium"},
    "design_certification_date": {"label": "design certification date", "type": "factoid", "difficulty": "medium"},
    "completion_date": {"label": "expected completion date", "type": "factoid", "difficulty": "medium"},
    "pdd_version": {"label": "PDD version", "type": "factoid", "difficulty": "easy"},
    "project_representative": {"label": "project representative", "type": "factoid", "difficulty": "medium"},
}

# Yes/No question templates for key_info enums
KEY_INFO_YESNO = {
    "scale": {
        "question": "Is project {gs_id} classified as a {value} project?",
        "options": ["Large Scale", "Small Scale", "Micro Scale"],
    },
    "activity_requirements": {
        "question": "Does project {gs_id} fall under the {value} activity requirement?",
        "options": ["Community Service Activity", "Renewable Energy Activity",
                     "Energy Efficiency Activity", "Waste Management Activity"],
    },
}

DATA_PARAM_FIELDS = {
    "data_parameter": {"label": "parameter name", "type": "factoid"},
    "unit": {"label": "unit of measurement", "type": "factoid"},
    "description": {"label": "description", "type": "factoid"},
    "source_of_data": {"label": "data source", "type": "factoid"},
    "values_applied": {"label": "applied value", "type": "factoid"},
    "measurement_methods": {"label": "measurement method", "type": "factoid"},
    "monitoring_frequency": {"label": "monitoring frequency", "type": "factoid"},
    "qa_qc_procedures": {"label": "QA/QC procedure", "type": "factoid"},
}


def make_qa(
    qa_id: str,
    question: str,
    answer: str,
    gs_id: str,
    *,
    answer_type: str = "extractive",
    difficulty: str = "medium",
    source_table: str = "",
    source_field: str = "",
    source_section: str = "",
) -> dict:
    """Create a single QA record."""
    return {
        "id": qa_id,
        "task": "T1",
        "difficulty": difficulty,
        "question": question,
        "answer": str(answer),
        "answer_type": answer_type,
        "project_gs_id": gs_id,
        "source_documents": ["PDD"],
        "source_section": source_section,
        "source_table": source_table,
        "source_field": source_field,
    }


async def generate_key_info_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_key_info."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, k.*
        FROM pdd_v15_key_info k
        JOIN pdd_v15_documents d ON k.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
    """))
    rows = r.fetchall()
    columns = list(r.keys())
    qa_pairs = []

    for row in rows:
        row_dict = dict(zip(columns, row))
        gs_id = row_dict["gs_id"]

        # Factoid questions
        for field, meta in KEY_INFO_FIELDS.items():
            val = row_dict.get(field)
            if val is None or str(val).strip() in ("", "N/A", "n/a", "None"):
                continue
            question = f"What is the {meta['label']} of project {gs_id}?"
            qa_pairs.append(make_qa(
                qa_id=f"t1_key_{gs_id}_{field}",
                question=question,
                answer=str(val),
                gs_id=gs_id,
                difficulty=meta.get("difficulty", "medium"),
                source_table="pdd_v15_key_info",
                source_field=field,
                source_section="KEY",
            ))

        # Yes/No questions from enums
        for field, meta in KEY_INFO_YESNO.items():
            val = row_dict.get(field)
            if val is None:
                continue
            # Positive case
            qa_pairs.append(make_qa(
                qa_id=f"t1_key_{gs_id}_{field}_yes",
                question=meta["question"].format(gs_id=gs_id, value=val),
                answer="Yes",
                gs_id=gs_id,
                answer_type="boolean",
                difficulty="easy",
                source_table="pdd_v15_key_info",
                source_field=field,
                source_section="KEY",
            ))
            # Negative case (pick a wrong option)
            wrong = [o for o in meta["options"] if o != val]
            if wrong:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_key_{gs_id}_{field}_no",
                    question=meta["question"].format(gs_id=gs_id, value=wrong[0]),
                    answer="No",
                    gs_id=gs_id,
                    answer_type="boolean",
                    difficulty="easy",
                    source_table="pdd_v15_key_info",
                    source_field=field,
                    source_section="KEY",
                ))

    return qa_pairs


async def generate_sdg_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_sdg_contributions."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, s.sdg_number, s.sdg_target, s.sdg_impact,
               s.annual_avg, s.units, s.impact_indicator, s.is_mandatory
        FROM pdd_v15_sdg_contributions s
        JOIN pdd_v15_documents d ON s.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
        ORDER BY d.gs_id, s.sdg_number
    """))
    rows = r.fetchall()
    qa_pairs = []

    # Group by project for list questions
    from collections import defaultdict
    project_sdgs = defaultdict(list)
    for gs_id, sdg_num, target, impact, avg, units, indicator, mandatory in rows:
        project_sdgs[gs_id].append({
            "sdg_number": sdg_num, "target": target, "impact": impact,
            "annual_avg": avg, "units": units, "indicator": indicator,
            "is_mandatory": mandatory,
        })

    for gs_id, sdgs in project_sdgs.items():
        # List question: which SDGs
        sdg_nums = sorted(set(s["sdg_number"] for s in sdgs if s["sdg_number"]))
        if sdg_nums:
            qa_pairs.append(make_qa(
                qa_id=f"t1_sdg_{gs_id}_list",
                question=f"Which Sustainable Development Goals (SDGs) does project {gs_id} contribute to?",
                answer=json.dumps(sdg_nums),
                gs_id=gs_id,
                answer_type="list",
                difficulty="medium",
                source_table="pdd_v15_sdg_contributions",
                source_field="sdg_number",
                source_section="KEY",
            ))

        # Count question
        qa_pairs.append(make_qa(
            qa_id=f"t1_sdg_{gs_id}_count",
            question=f"How many SDG contributions does project {gs_id} claim?",
            answer=str(len(sdgs)),
            gs_id=gs_id,
            answer_type="numeric",
            difficulty="easy",
            source_table="pdd_v15_sdg_contributions",
            source_field="sdg_number",
            source_section="KEY",
        ))

        # Per-SDG detail questions (sample up to 3)
        for s in sdgs[:3]:
            if s["impact"] and s["sdg_number"]:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_sdg_{gs_id}_sdg{s['sdg_number']}_impact",
                    question=f"What is the expected impact of project {gs_id} on SDG {s['sdg_number']}?",
                    answer=str(s["impact"]),
                    gs_id=gs_id,
                    difficulty="hard",
                    source_table="pdd_v15_sdg_contributions",
                    source_field="sdg_impact",
                    source_section="KEY",
                ))

    return qa_pairs


async def generate_boundary_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_boundary_sources (Section B.3)."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, b.source_name, b.ghg, b.included, b.justification
        FROM pdd_v15_boundary_sources b
        JOIN pdd_v15_documents d ON b.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
        ORDER BY d.gs_id, b.sort_order
    """))
    rows = r.fetchall()
    qa_pairs = []

    from collections import defaultdict
    project_bounds = defaultdict(list)
    for gs_id, source, ghg, included, just in rows:
        project_bounds[gs_id].append({
            "source": source, "ghg": ghg, "included": included, "justification": just
        })

    for gs_id, bounds in project_bounds.items():
        # List: excluded sources
        excluded = [b for b in bounds if b["included"] is False]
        included = [b for b in bounds if b["included"] is True]

        if excluded:
            excl_sources = list(set(b["source"] for b in excluded if b["source"]))
            if excl_sources:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_bound_{gs_id}_excluded",
                    question=f"Which emission sources are excluded from the project boundary of {gs_id}?",
                    answer=json.dumps(excl_sources),
                    gs_id=gs_id,
                    answer_type="list",
                    difficulty="medium",
                    source_table="pdd_v15_boundary_sources",
                    source_field="source_name",
                    source_section="B.3",
                ))

        # Count
        qa_pairs.append(make_qa(
            qa_id=f"t1_bound_{gs_id}_count",
            question=f"How many GHG emission sources are included in the boundary of project {gs_id}?",
            answer=str(len(included)),
            gs_id=gs_id,
            answer_type="numeric",
            difficulty="easy",
            source_table="pdd_v15_boundary_sources",
            source_field="included",
            source_section="B.3",
        ))

        # Yes/No for specific sources (sample 2)
        for b in bounds[:2]:
            if b["source"] and b["ghg"]:
                ans = "Yes" if b["included"] else "No"
                qa_pairs.append(make_qa(
                    qa_id=f"t1_bound_{gs_id}_{b['ghg'][:10]}_{b['source'][:10]}_inc",
                    question=f"Is {b['ghg']} from {b['source']} included in the project boundary of {gs_id}?",
                    answer=ans,
                    gs_id=gs_id,
                    answer_type="boolean",
                    difficulty="medium",
                    source_table="pdd_v15_boundary_sources",
                    source_field="included",
                    source_section="B.3",
                ))

    return qa_pairs


async def generate_data_params_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_data_parameters (Section B.6/B.7)."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, p.parameter_type, p.data_parameter, p.unit,
               p.description, p.source_of_data, p.values_applied,
               p.measurement_methods, p.monitoring_frequency, p.qa_qc_procedures
        FROM pdd_v15_data_parameters p
        JOIN pdd_v15_documents d ON p.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
          AND p.data_parameter IS NOT NULL
          AND p.data_parameter != ''
        ORDER BY d.gs_id, p.sort_order
    """))
    rows = r.fetchall()
    qa_pairs = []

    from collections import defaultdict
    project_params = defaultdict(list)
    for row in rows:
        gs_id = row[0]
        project_params[gs_id].append({
            "type": row[1], "name": row[2], "unit": row[3],
            "description": row[4], "source": row[5], "values": row[6],
            "methods": row[7], "frequency": row[8], "qaqc": row[9],
        })

    for gs_id, params in project_params.items():
        fixed = [p for p in params if p["type"] == "fixed_ex_ante"]
        monitored = [p for p in params if p["type"] == "monitored"]

        # Count questions
        if fixed:
            qa_pairs.append(make_qa(
                qa_id=f"t1_param_{gs_id}_fixed_count",
                question=f"How many fixed ex-ante parameters does project {gs_id} define?",
                answer=str(len(fixed)),
                gs_id=gs_id,
                answer_type="numeric",
                difficulty="easy",
                source_table="pdd_v15_data_parameters",
                source_field="parameter_type",
                source_section="B.6",
            ))

        if monitored:
            qa_pairs.append(make_qa(
                qa_id=f"t1_param_{gs_id}_monitored_count",
                question=f"How many monitored parameters does project {gs_id} define?",
                answer=str(len(monitored)),
                gs_id=gs_id,
                answer_type="numeric",
                difficulty="easy",
                source_table="pdd_v15_data_parameters",
                source_field="parameter_type",
                source_section="B.7",
            ))

        # Per-parameter cell extraction (sample up to 5 per project)
        for p in params[:5]:
            name = p["name"]
            if not name or len(name) < 2:
                continue
            safe_name = name[:20].replace(" ", "_").replace("/", "_")

            if p["unit"]:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_param_{gs_id}_{safe_name}_unit",
                    question=f"What is the unit of measurement for parameter '{name}' in project {gs_id}?",
                    answer=p["unit"],
                    gs_id=gs_id,
                    difficulty="medium",
                    source_table="pdd_v15_data_parameters",
                    source_field="unit",
                    source_section="B.6" if p["type"] == "fixed_ex_ante" else "B.7",
                ))

            if p["source"]:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_param_{gs_id}_{safe_name}_source",
                    question=f"What is the data source for parameter '{name}' in project {gs_id}?",
                    answer=p["source"],
                    gs_id=gs_id,
                    difficulty="hard",
                    source_table="pdd_v15_data_parameters",
                    source_field="source_of_data",
                    source_section="B.6" if p["type"] == "fixed_ex_ante" else "B.7",
                ))

    return qa_pairs


async def generate_ex_ante_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_ex_ante_estimates (Section B.6 Table 7)."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, e.year, e.baseline_estimate, e.project_estimate, e.net_benefit
        FROM pdd_v15_ex_ante_estimates e
        JOIN pdd_v15_documents d ON e.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
          AND e.net_benefit IS NOT NULL
        ORDER BY d.gs_id, e.year
    """))
    rows = r.fetchall()
    qa_pairs = []

    from collections import defaultdict
    project_ests = defaultdict(list)
    for gs_id, year, baseline, project, net in rows:
        project_ests[gs_id].append({
            "year": year, "baseline": baseline, "project": project, "net": net
        })

    for gs_id, ests in project_ests.items():
        # Total net benefit
        total_net = sum(e["net"] for e in ests if e["net"])
        if total_net:
            qa_pairs.append(make_qa(
                qa_id=f"t1_exante_{gs_id}_total_net",
                question=f"What is the total expected net emission reduction (ex-ante) for project {gs_id} across all crediting years?",
                answer=f"{total_net:,.0f} tCO2e",
                gs_id=gs_id,
                answer_type="numeric",
                difficulty="medium",
                source_table="pdd_v15_ex_ante_estimates",
                source_field="net_benefit",
                source_section="B.6",
            ))

        # Per-year (sample first and last year)
        for e in [ests[0], ests[-1]] if len(ests) > 1 else ests:
            if e["net"] and e["year"]:
                qa_pairs.append(make_qa(
                    qa_id=f"t1_exante_{gs_id}_y{e['year']}_net",
                    question=f"What is the estimated net emission reduction for project {gs_id} in year {e['year']}?",
                    answer=f"{e['net']:,.0f} tCO2e",
                    gs_id=gs_id,
                    answer_type="numeric",
                    difficulty="medium",
                    source_table="pdd_v15_ex_ante_estimates",
                    source_field="net_benefit",
                    source_section="B.6",
                ))

        # Number of crediting years
        qa_pairs.append(make_qa(
            qa_id=f"t1_exante_{gs_id}_years_count",
            question=f"How many crediting years are included in the ex-ante estimate for project {gs_id}?",
            answer=str(len(ests)),
            gs_id=gs_id,
            answer_type="numeric",
            difficulty="easy",
            source_table="pdd_v15_ex_ante_estimates",
            source_field="year",
            source_section="B.6",
        ))

    return qa_pairs


async def generate_safeguarding_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_safeguarding (Appendix 1)."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, s.total_questions, s.yes_count, s.no_count,
               s.na_count, s.potentially_count
        FROM pdd_v15_safeguarding s
        JOIN pdd_v15_documents d ON s.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
    """))
    rows = r.fetchall()
    qa_pairs = []

    for gs_id, total, yes, no, na, pot in rows:
        if total:
            qa_pairs.append(make_qa(
                qa_id=f"t1_safe_{gs_id}_total",
                question=f"How many safeguarding assessment questions were answered for project {gs_id}?",
                answer=str(total),
                gs_id=gs_id,
                answer_type="numeric",
                difficulty="medium",
                source_table="pdd_v15_safeguarding",
                source_field="total_questions",
                source_section="Appendix_1",
            ))
        if yes is not None:
            qa_pairs.append(make_qa(
                qa_id=f"t1_safe_{gs_id}_yes",
                question=f"How many safeguarding principles did project {gs_id} answer 'Yes' to?",
                answer=str(yes),
                gs_id=gs_id,
                answer_type="numeric",
                difficulty="hard",
                source_table="pdd_v15_safeguarding",
                source_field="yes_count",
                source_section="Appendix_1",
            ))

    return qa_pairs


async def generate_contact_qa(conn) -> list[dict]:
    """Generate QA from pdd_v15_contacts (Appendix 2)."""
    from sqlalchemy import text

    r = await conn.execute(text("""
        SELECT d.gs_id, c.organization_name, c.country, c.contact_person, c.email
        FROM pdd_v15_contacts c
        JOIN pdd_v15_documents d ON c.pdd_document_id = d.id
        WHERE d.parsing_status = 'completed'
          AND c.organization_name IS NOT NULL
        ORDER BY d.gs_id, c.sort_order
    """))
    rows = r.fetchall()
    qa_pairs = []

    from collections import defaultdict
    project_contacts = defaultdict(list)
    for gs_id, org, country, person, email in rows:
        project_contacts[gs_id].append({
            "org": org, "country": country, "person": person, "email": email
        })

    for gs_id, contacts in project_contacts.items():
        # First contact org
        if contacts[0]["org"]:
            qa_pairs.append(make_qa(
                qa_id=f"t1_contact_{gs_id}_org",
                question=f"What is the primary contact organization for project {gs_id}?",
                answer=contacts[0]["org"],
                gs_id=gs_id,
                difficulty="medium",
                source_table="pdd_v15_contacts",
                source_field="organization_name",
                source_section="Appendix_2",
            ))

    return qa_pairs


async def main(dry_run: bool = False, output_file: str = "qa_t1.jsonl"):
    from sqlalchemy.ext.asyncio import create_async_engine
    engine = create_async_engine(db_url, connect_args={"statement_cache_size": 0})

    async with engine.connect() as conn:
        generators = [
            ("key_info", generate_key_info_qa),
            ("sdg", generate_sdg_qa),
            ("boundary", generate_boundary_qa),
            ("data_params", generate_data_params_qa),
            ("ex_ante", generate_ex_ante_qa),
            ("safeguarding", generate_safeguarding_qa),
            ("contacts", generate_contact_qa),
        ]

        all_qa = []
        for name, gen_fn in generators:
            qa = await gen_fn(conn)
            print(f"  {name:20s}: {len(qa):>5} QA pairs")
            all_qa.extend(qa)

    await engine.dispose()

    # Stats
    from collections import Counter
    by_type = Counter(q["answer_type"] for q in all_qa)
    by_diff = Counter(q["difficulty"] for q in all_qa)
    by_section = Counter(q["source_section"] for q in all_qa)

    print(f"\n{'='*50}")
    print(f"Total T1 QA pairs: {len(all_qa)}")
    print(f"\nBy answer type: {dict(by_type)}")
    print(f"By difficulty:  {dict(by_diff)}")
    print(f"By section:     {dict(by_section)}")

    if dry_run:
        print("\n[DRY RUN] No files written.")
        return

    # Write output
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    out_path = OUTPUT_DIR / output_file

    with open(out_path, "w") as f:
        for qa in all_qa:
            f.write(json.dumps(qa, ensure_ascii=False) + "\n")

    print(f"\nSaved to {out_path}")
    print(f"File size: {out_path.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate T1 QA pairs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output", default="qa_t1.jsonl")
    args = parser.parse_args()

    asyncio.run(main(dry_run=args.dry_run, output_file=args.output))
