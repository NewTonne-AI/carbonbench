#!/usr/bin/env python3
"""
Generate T2 gold annotations using Claude Opus with full document context.

For each T2d (full 4-stage chain) QA pair:
1. Load PDD + MR + VR document texts (LandingAI cache or PyMuPDF fallback)
2. Send to Claude Opus 4.6 with the question
3. Get document-grounded explanation with section references

Usage:
    python scripts/generate_t2_gold_annotations.py --dry-run   # preview docs
    python scripts/generate_t2_gold_annotations.py              # generate all
    python scripts/generate_t2_gold_annotations.py --limit 3    # test with 3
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

DOWNLOADS = Path(__file__).resolve().parent.parent / "downloads"
CARBONBENCH_DIR = Path(__file__).resolve().parent.parent / "carbonbench"

# Token budget per document (to fit 3 docs + prompt in ~200K tokens)
MAX_CHARS_PER_DOC = 200_000  # ~50K tokens


def find_doc_text(gs_id: str, doc_type: str) -> tuple[str, str]:
    """Find best available document text for a project.

    Returns (text, source) where source is 'landing_cache' or 'pymupdf'.
    """
    gs_dir = DOWNLOADS / gs_id
    if not gs_dir.exists():
        return "", "not_found"

    # Strategy 1: LandingAI cache (best quality)
    best_cache_text = ""
    for cache_path in sorted(gs_dir.rglob(".landing_cache*.json")):
        try:
            stem = cache_path.name.lower()
            cache_stem = cache_path.name.replace('.landing_cache_', '').replace('.json', '').lower()

            # Classify by doc type
            if doc_type == "PDD":
                if 'pdd' in cache_stem or 'design' in cache_stem or cache_path.name == '.landing_cache.json':
                    with open(cache_path) as f:
                        data = json.load(f)
                    text = data.get('full_text', '')
                    if len(text) > len(best_cache_text):
                        best_cache_text = text
            elif doc_type == "MR":
                if 'monitoring' in cache_stem or '_mr_' in cache_stem:
                    with open(cache_path) as f:
                        data = json.load(f)
                    text = data.get('full_text', '')
                    if len(text) > len(best_cache_text):
                        best_cache_text = text
            elif doc_type == "VR":
                if 'verification' in cache_stem or 'fvr' in cache_stem or '_vr_' in cache_stem:
                    with open(cache_path) as f:
                        data = json.load(f)
                    text = data.get('full_text', '')
                    if len(text) > len(best_cache_text):
                        best_cache_text = text
        except (json.JSONDecodeError, KeyError):
            pass

    if best_cache_text:
        return best_cache_text[:MAX_CHARS_PER_DOC], "landing_cache"

    # Strategy 2: PyMuPDF direct extraction from PDF
    try:
        import fitz
    except ImportError:
        return "", "no_pymupdf"

    keywords = {
        "PDD": ["pdd", "design document", "_dd_"],
        "MR": ["monitoring", "_mr_", "monitoring-report"],
        "VR": ["verification", "ver report", "_vr_", "fvr"],
    }

    best_pdf_text = ""
    for pdf_path in sorted(gs_dir.rglob("*.pdf")):
        fn = pdf_path.name.lower()
        if any(kw in fn for kw in keywords.get(doc_type, [])):
            try:
                doc = fitz.open(str(pdf_path))
                text = ""
                for page in doc:
                    text += page.get_text()
                    if len(text) > MAX_CHARS_PER_DOC:
                        break
                doc.close()
                if len(text) > len(best_pdf_text):
                    best_pdf_text = text
            except Exception:
                pass

    if best_pdf_text:
        return best_pdf_text[:MAX_CHARS_PER_DOC], "pymupdf"

    return "", "not_found"


def build_prompt(question: str, answer: str, pdd_text: str, mr_text: str, vr_text: str, gs_id: str) -> str:
    """Build the Claude prompt with document context."""
    return f"""You are an expert carbon credit analyst reviewing project {gs_id} documents.

Below are three documents from a Gold Standard carbon credit project:
1. PDD (Project Design Document) — contains ex-ante emission reduction estimates
2. MR (Monitoring Report) — contains actual monitored emission reductions
3. VR (Verification Report) — contains independently verified emission reductions

Your task: Answer the question below with a detailed, document-grounded explanation.
- Cite specific sections, tables, or page references from the documents
- Explain WHY differences exist between documents (methodology changes, external factors, etc.)
- Provide quantitative comparisons with actual numbers from the documents
- Keep the answer concise but thorough (3-5 sentences)

=== PDD DOCUMENT ===
{pdd_text[:80000]}

=== MONITORING REPORT ===
{mr_text[:80000]}

=== VERIFICATION REPORT ===
{vr_text[:80000]}

=== EXISTING ANSWER (auto-generated, may lack context) ===
{answer}

=== QUESTION ===
{question}

Provide a document-grounded expert answer. Reference specific sections/tables from the documents above. Explain the reasoning behind any deviations or patterns observed."""


async def generate_gold_annotations(
    qa_pairs: list[dict],
    dry_run: bool = False,
    limit: int = 0,
) -> list[dict]:
    """Generate gold annotations for T2d QA pairs using Claude."""
    import anthropic

    client = anthropic.Anthropic()
    results = []

    # Group by project to load docs once per project
    project_qa = defaultdict(list)
    for qa in qa_pairs:
        project_qa[qa["project_gs_id"]].append(qa)

    projects = sorted(project_qa.keys())
    if limit:
        projects = projects[:limit]

    for i, gs_id in enumerate(projects):
        print(f"\n[{i+1}/{len(projects)}] {gs_id}")

        # Load documents
        pdd_text, pdd_src = find_doc_text(gs_id, "PDD")
        mr_text, mr_src = find_doc_text(gs_id, "MR")
        vr_text, vr_src = find_doc_text(gs_id, "VR")

        doc_chars = len(pdd_text) + len(mr_text) + len(vr_text)
        doc_tokens_est = doc_chars // 4

        print(f"  PDD: {len(pdd_text):>8,} chars ({pdd_src})")
        print(f"  MR:  {len(mr_text):>8,} chars ({mr_src})")
        print(f"  VR:  {len(vr_text):>8,} chars ({vr_src})")
        print(f"  Total: ~{doc_tokens_est:,} tokens")

        if dry_run:
            for qa in project_qa[gs_id]:
                results.append({**qa, "gold_explanation": "[DRY RUN]", "doc_sources": {
                    "pdd": pdd_src, "mr": mr_src, "vr": vr_src
                }})
            continue

        if not pdd_text and not mr_text:
            print(f"  SKIP: no document text available")
            continue

        for qa in project_qa[gs_id]:
            prompt = build_prompt(
                qa["question"], qa["answer"],
                pdd_text, mr_text, vr_text, gs_id
            )

            try:
                response = client.messages.create(
                    model="claude-sonnet-4-6",
                    max_tokens=1024,
                    messages=[{"role": "user", "content": prompt}],
                )
                gold = response.content[0].text

                results.append({
                    **qa,
                    "gold_explanation": gold,
                    "doc_sources": {"pdd": pdd_src, "mr": mr_src, "vr": vr_src},
                    "annotation_model": "claude-sonnet-4-6",
                    "input_tokens": response.usage.input_tokens,
                    "output_tokens": response.usage.output_tokens,
                })
                print(f"  ✓ {qa['id']}: {len(gold)} chars ({response.usage.input_tokens} in / {response.usage.output_tokens} out)")

            except Exception as e:
                print(f"  ✗ {qa['id']}: {e}")
                results.append({**qa, "gold_explanation": f"ERROR: {e}"})

    return results


def main():
    parser = argparse.ArgumentParser(description="Generate T2 gold annotations")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=0, help="Limit number of projects")
    parser.add_argument("--subtasks", default="T2d", help="Comma-separated subtasks (default: T2d)")
    args = parser.parse_args()

    # Load T2 QA pairs
    t2_path = CARBONBENCH_DIR / "qa_t2.jsonl"
    with open(t2_path) as f:
        all_t2 = [json.loads(line) for line in f if line.strip()]

    # Filter to target subtasks
    target_subtasks = set(args.subtasks.split(","))
    qa_pairs = [q for q in all_t2 if q.get("subtask") in target_subtasks]
    print(f"T2 QA pairs: {len(all_t2)} total, {len(qa_pairs)} in {target_subtasks}")

    # Group by project
    projects = set(q["project_gs_id"] for q in qa_pairs)
    print(f"Projects: {len(projects)}")

    results = asyncio.run(generate_gold_annotations(
        qa_pairs, dry_run=args.dry_run, limit=args.limit
    ))

    # Save
    out_path = CARBONBENCH_DIR / "qa_t2_gold.jsonl"
    with open(out_path, "w") as f:
        for r in results:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"\n{'='*50}")
    print(f"Gold annotations: {len(results)}")
    print(f"Saved to {out_path}")

    if not args.dry_run:
        total_in = sum(r.get("input_tokens", 0) for r in results)
        total_out = sum(r.get("output_tokens", 0) for r in results)
        cost = total_in * 3 / 1_000_000 + total_out * 15 / 1_000_000
        print(f"Tokens: {total_in:,} in + {total_out:,} out")
        print(f"Estimated cost: ${cost:.2f}")


if __name__ == "__main__":
    main()
