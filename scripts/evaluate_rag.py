#!/usr/bin/env python3
"""
CarbonBench RAG evaluation script.

Evaluates Naive RAG and GraphRAG pipelines on CarbonBench benchmark.
Reuses scoring functions from evaluate_baseline.py for consistency.

Pipeline: Load docs → Chunk → Embed → Retrieve top-k → Generate → Score

Usage:
    cd backend
    python scripts/evaluate_rag.py --method naive --limit 10 --dry-run
    python scripts/evaluate_rag.py --method naive --task T1
    python scripts/evaluate_rag.py --method naive
    python scripts/evaluate_rag.py --method graphrag
    python scripts/evaluate_rag.py --method hybrid
"""
import argparse
import html
import json
import logging
import math
import os
import re
import sys
import time
from collections import defaultdict
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

# ---------------------------------------------------------------------------
# Path setup
# ---------------------------------------------------------------------------
SCRIPT_DIR = Path(__file__).resolve().parent
BACKEND_DIR = SCRIPT_DIR.parent
PROJECT_ROOT = BACKEND_DIR.parent
DOWNLOADS_DIR = BACKEND_DIR / "downloads"
CARBONBENCH_DIR = BACKEND_DIR / "carbonbench"
RAG_CACHE_DIR = CARBONBENCH_DIR / "rag_cache"
RESULTS_DIR = CARBONBENCH_DIR / "baseline_results"

sys.path.insert(0, str(BACKEND_DIR))

# Load .env
try:
    from dotenv import load_dotenv
    load_dotenv(PROJECT_ROOT / ".env")
except ImportError:
    pass

# Import scoring from baseline
from scripts.evaluate_baseline import (
    compute_score,
    aggregate_scores,
    EvalResult,
    LLMResponse,
    compute_cost,
    print_summary,
    MODEL_CONFIGS,
    load_test_data,
    SYSTEM_PROMPT as BASELINE_SYSTEM_PROMPT,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger("carbonbench-rag")

# Try numpy for fast cosine similarity
try:
    import numpy as np
    HAS_NUMPY = True
except ImportError:
    HAS_NUMPY = False
    logger.warning("numpy not available — using pure Python cosine similarity (slower)")

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
EMBEDDING_MODEL = "text-embedding-3-small"
EMBEDDING_DIM = 1536
DEFAULT_CHUNK_SIZE = 1500  # chars (~400 tokens)
DEFAULT_CHUNK_OVERLAP = 200
DEFAULT_TOP_K = 5
DEFAULT_READER = "gpt4o"

RAG_SYSTEM_PROMPT = (
    "You are answering questions about Gold Standard carbon credit projects. "
    "Use the provided document excerpts to answer the question. "
    "If the answer is clearly stated in the excerpts, extract it directly. "
    "If not explicitly stated, use your best judgment based on the context.\n\n"
    "Answer concisely and precisely. Follow these formatting rules:\n"
    "- For Yes/No questions, answer only 'Yes' or 'No'.\n"
    "- For numeric answers, respond with just the number (include units only if asked).\n"
    "- For list answers, respond with a JSON array, e.g. [\"item1\", \"item2\"].\n"
    "- For text answers, be direct and factual. Do not add explanations unless asked.\n"
    "- If the answer is a count, respond with just the integer.\n"
)

# ---------------------------------------------------------------------------
# Document loading & text cleaning
# ---------------------------------------------------------------------------


def find_project_dir(gs_id: str) -> Optional[Path]:
    """Find project download directory by GS ID."""
    # Try exact match (e.g., downloads/GS7465/)
    exact = DOWNLOADS_DIR / gs_id
    if exact.exists() and exact.is_dir():
        return exact
    # Try prefix match (e.g., downloads/GS1001 - Project Name - Region/)
    for d in DOWNLOADS_DIR.iterdir():
        if d.is_dir() and d.name.startswith(gs_id + " "):
            return d
        # Also try without space (e.g., GS1001-)
        if d.is_dir() and d.name.startswith(gs_id + "-"):
            return d
    return None


def find_cache_files(project_dir: Path) -> list[Path]:
    """Find all .landing_cache*.json files recursively."""
    return sorted(project_dir.rglob(".landing_cache*.json"))


def clean_html_text(text: str) -> str:
    """Remove HTML markup and semantic tags from cache text."""
    if not text:
        return ""
    # Remove semantic logo/image tags: <::logo: ... ::>
    text = re.sub(r"<::.*?::>", "", text, flags=re.DOTALL)
    # Remove anchor tags: <a id='...'>...</a>
    text = re.sub(r"<a\s+id=['\"].*?['\"]>\s*</a>", "", text)
    # Replace page breaks
    text = re.sub(r"<!--\s*PAGE BREAK\s*-->", "\n\n", text)
    # Convert table HTML to readable format
    text = re.sub(r"</?table[^>]*>", "\n", text)
    text = re.sub(r"</?thead[^>]*>", "", text)
    text = re.sub(r"</?tbody[^>]*>", "", text)
    text = re.sub(r"<tr[^>]*>", "", text)
    text = re.sub(r"</tr>", "\n", text)
    text = re.sub(r"<t[dh][^>]*>", "", text)
    text = re.sub(r"</t[dh]>", " | ", text)
    # Remove remaining HTML tags
    text = re.sub(r"</?[^>]+>", "", text)
    # Decode HTML entities
    text = html.unescape(text)
    # Collapse excessive whitespace
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def format_table_as_text(table: dict) -> str:
    """Format a structured table dict as readable text for embedding."""
    headers = table.get("headers", [])
    rows = table.get("rows", [])
    page = table.get("page", "?")

    if not headers and not rows:
        return ""

    lines = [f"[Table from page {page}]"]
    if headers:
        lines.append(" | ".join(str(h) for h in headers))
        lines.append("-" * min(80, sum(len(str(h)) + 3 for h in headers)))
    for row in rows:
        lines.append(" | ".join(str(c) for c in row))
    return "\n".join(lines)


def load_project_texts(gs_id: str) -> tuple[list[dict], int]:
    """Load all cached document texts for a project.

    Returns:
        (chunks_input, total_pages): list of {source, page_num, text} dicts
        and total page count across all documents.
    """
    project_dir = find_project_dir(gs_id)
    if not project_dir:
        return [], 0

    cache_files = find_cache_files(project_dir)
    if not cache_files:
        return [], 0

    page_chunks: list[dict] = []
    total_pages = 0

    for cf in cache_files:
        try:
            with open(cf) as f:
                cache = json.load(f)
        except (json.JSONDecodeError, OSError):
            continue

        source = cache.get("source_file", str(cf.relative_to(BACKEND_DIR)))
        # Extract short doc name from path
        doc_name = Path(source).stem if source else cf.stem

        # Process pages
        for page in cache.get("pages", []):
            page_num = page.get("page_num", 0)
            page_text = clean_html_text(page.get("text", ""))
            if page_text.strip() and len(page_text.strip()) > 20:
                page_chunks.append({
                    "source": doc_name,
                    "page_num": page_num,
                    "text": page_text,
                    "type": "page",
                })
            total_pages += 1

        # Process tables as separate chunks (structured data is critical)
        for table in cache.get("all_tables", []):
            table_text = format_table_as_text(table)
            if table_text.strip() and len(table_text.strip()) > 30:
                page_chunks.append({
                    "source": doc_name,
                    "page_num": table.get("page", 0),
                    "text": table_text,
                    "type": "table",
                })

    return page_chunks, total_pages


# ---------------------------------------------------------------------------
# Chunking
# ---------------------------------------------------------------------------


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Split text into overlapping chunks with sentence-boundary awareness."""
    if not text.strip():
        return []

    # If text fits in one chunk, return as-is
    if len(text) <= chunk_size:
        return [text.strip()]

    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        chunk = text[start:end]

        # If not at end, try to break at a natural boundary
        if end < text_len:
            # Try paragraph break first
            last_para = chunk.rfind("\n\n")
            if last_para > chunk_size * 0.5:
                end = start + last_para + 2
                chunk = text[start:end]
            else:
                # Try sentence break
                last_sent = max(chunk.rfind(". "), chunk.rfind(".\n"))
                if last_sent > chunk_size * 0.3:
                    end = start + last_sent + 2
                    chunk = text[start:end]

        stripped = chunk.strip()
        if stripped:
            chunks.append(stripped)

        # Move forward with overlap
        next_start = end - overlap
        if next_start <= start:
            next_start = end  # Prevent infinite loop
        start = next_start

    return chunks


def build_chunks_for_project(
    gs_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Build all text chunks for a project's documents."""
    page_items, total_pages = load_project_texts(gs_id)
    if not page_items:
        return []

    all_chunks = []
    for item in page_items:
        prefix = f"[{item['source']}, page {item['page_num']}]"
        text = item["text"]

        if item["type"] == "table":
            # Keep tables as single chunks (usually small enough)
            if len(text) <= chunk_size * 1.5:
                all_chunks.append(f"{prefix}\n{text}")
            else:
                for sub in chunk_text(text, chunk_size, overlap):
                    all_chunks.append(f"{prefix}\n{sub}")
        else:
            # Split page text if needed
            sub_chunks = chunk_text(text, chunk_size, overlap)
            for sub in sub_chunks:
                all_chunks.append(f"{prefix}\n{sub}")

    return all_chunks


# ---------------------------------------------------------------------------
# Embedding & Vector Index
# ---------------------------------------------------------------------------


def get_embeddings_batch(
    texts: list[str],
    model: str = EMBEDDING_MODEL,
) -> list[list[float]]:
    """Get embeddings using OpenAI API with batching."""
    import openai

    client = openai.OpenAI()
    all_embeddings: list[list[float]] = []
    batch_size = 512  # OpenAI limit is 2048, but 512 is safer

    for i in range(0, len(texts), batch_size):
        batch = texts[i : i + batch_size]
        # Truncate very long texts (embedding model limit ~8191 tokens)
        batch = [t[:30000] for t in batch]  # ~8K tokens safety limit
        response = client.embeddings.create(model=model, input=batch)
        batch_embs = [item.embedding for item in response.data]
        all_embeddings.extend(batch_embs)

    return all_embeddings


def cosine_similarity_np(query: list[float], matrix: Any) -> Any:
    """Compute cosine similarity between query and all rows in matrix (numpy)."""
    q = np.array(query)
    q_norm = np.linalg.norm(q)
    if q_norm == 0:
        return np.zeros(len(matrix))
    m_norms = np.linalg.norm(matrix, axis=1)
    m_norms[m_norms == 0] = 1.0  # Avoid division by zero
    return (matrix @ q) / (m_norms * q_norm)


def cosine_similarity_pure(query: list[float], vectors: list[list[float]]) -> list[float]:
    """Pure Python cosine similarity (fallback)."""
    q_norm = math.sqrt(sum(x * x for x in query))
    if q_norm == 0:
        return [0.0] * len(vectors)

    results = []
    for vec in vectors:
        dot = sum(a * b for a, b in zip(query, vec))
        v_norm = math.sqrt(sum(x * x for x in vec))
        if v_norm == 0:
            results.append(0.0)
        else:
            results.append(dot / (q_norm * v_norm))
    return results


@dataclass
class ProjectIndex:
    """Vector index for a single project's documents."""

    gs_id: str
    chunks: list[str]
    embeddings: Any  # np.ndarray or list[list[float]]
    chunk_count: int = 0

    def retrieve(
        self, query_embedding: list[float], top_k: int = DEFAULT_TOP_K
    ) -> list[tuple[str, float]]:
        """Retrieve top-k most similar chunks."""
        if not self.chunks:
            return []

        if HAS_NUMPY:
            scores = cosine_similarity_np(query_embedding, self.embeddings)
            top_indices = np.argsort(scores)[::-1][:top_k]
            return [(self.chunks[i], float(scores[i])) for i in top_indices]
        else:
            scores = cosine_similarity_pure(query_embedding, self.embeddings)
            indexed = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
            return [(self.chunks[i], s) for i, s in indexed[:top_k]]


def build_project_index(
    gs_id: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
    force_rebuild: bool = False,
) -> ProjectIndex:
    """Build or load cached vector index for a project."""
    cache_file = RAG_CACHE_DIR / f"{gs_id}_index.json"

    # Try loading from cache
    if cache_file.exists() and not force_rebuild:
        try:
            with open(cache_file) as f:
                cached = json.load(f)
            chunks = cached["chunks"]
            embeddings = cached["embeddings"]
            if HAS_NUMPY:
                embeddings = np.array(embeddings, dtype=np.float32)
            return ProjectIndex(
                gs_id=gs_id,
                chunks=chunks,
                embeddings=embeddings,
                chunk_count=len(chunks),
            )
        except (json.JSONDecodeError, KeyError, OSError) as e:
            logger.warning("Cache load failed for %s: %s", gs_id, e)

    # Build from documents
    chunks = build_chunks_for_project(gs_id, chunk_size, overlap)
    if not chunks:
        logger.warning("No document chunks found for %s", gs_id)
        return ProjectIndex(gs_id=gs_id, chunks=[], embeddings=[], chunk_count=0)

    logger.info("Embedding %d chunks for %s...", len(chunks), gs_id)
    embeddings_list = get_embeddings_batch(chunks)

    # Cache to disk
    RAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    with open(cache_file, "w") as f:
        json.dump(
            {
                "gs_id": gs_id,
                "chunks": chunks,
                "embeddings": embeddings_list,
                "chunk_count": len(chunks),
                "chunk_size": chunk_size,
                "overlap": overlap,
                "embedding_model": EMBEDDING_MODEL,
                "created_at": datetime.now(timezone.utc).isoformat(),
            },
            f,
        )

    if HAS_NUMPY:
        embeddings = np.array(embeddings_list, dtype=np.float32)
    else:
        embeddings = embeddings_list

    return ProjectIndex(
        gs_id=gs_id,
        chunks=chunks,
        embeddings=embeddings,
        chunk_count=len(chunks),
    )


# ---------------------------------------------------------------------------
# RAG Generation
# ---------------------------------------------------------------------------


def build_rag_prompt(question: str, retrieved: list[tuple[str, float]]) -> str:
    """Build user prompt with retrieved context."""
    parts = []
    for i, (chunk, score) in enumerate(retrieved, 1):
        parts.append(f"--- Excerpt {i} ---\n{chunk}")
    context = "\n\n".join(parts)
    return f"Document excerpts:\n\n{context}\n\n---\nQuestion: {question}"


def call_rag_reader(
    question: str,
    retrieved: list[tuple[str, float]],
    model_key: str = DEFAULT_READER,
) -> LLMResponse:
    """Call the reader LLM with retrieved context."""
    import openai

    config = MODEL_CONFIGS[model_key]
    user_prompt = build_rag_prompt(question, retrieved)

    client = openai.OpenAI()
    t0 = time.monotonic()
    try:
        token_param = (
            "max_completion_tokens" if "gpt-5" in config["model_id"] else "max_tokens"
        )
        response = client.chat.completions.create(
            model=config["model_id"],
            **{token_param: 512},
            messages=[
                {"role": "system", "content": RAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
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
    except Exception as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(
            text="",
            input_tokens=0,
            output_tokens=0,
            latency_ms=latency,
            error=str(e),
        )


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------


def run_rag_evaluation(
    qa_pairs: list[dict],
    indices: dict[str, ProjectIndex],
    model_key: str = DEFAULT_READER,
    top_k: int = DEFAULT_TOP_K,
    dry_run: bool = False,
) -> list[EvalResult]:
    """Run RAG evaluation on all QA pairs."""
    logger.info(
        "Starting RAG evaluation: reader=%s, qa_pairs=%d, top_k=%d, dry_run=%s",
        MODEL_CONFIGS[model_key]["display_name"],
        len(qa_pairs),
        top_k,
        dry_run,
    )

    # Pre-compute question embeddings in batch for efficiency
    questions = [qa["question"] for qa in qa_pairs]
    if not dry_run:
        logger.info("Embedding %d questions...", len(questions))
        question_embeddings = get_embeddings_batch(questions)
    else:
        question_embeddings = [[] for _ in questions]

    results: list[EvalResult] = []
    context_hits = 0
    context_misses = 0

    for i, qa in enumerate(qa_pairs):
        qa_id = qa["id"]
        question = qa["question"]
        gold = qa["answer"]
        answer_type = qa["answer_type"]
        task = qa["task"]
        subtask = qa.get("subtask")
        difficulty = qa["difficulty"]
        gs_id = qa["project_gs_id"]

        if dry_run:
            # Dry-run: simulate with gold answer
            predicted = gold
            resp = LLMResponse(
                text=gold,
                input_tokens=len(question.split()) * 4,
                output_tokens=len(gold.split()) * 2,
                latency_ms=0.0,
            )
            context_hits += 1
        else:
            # Retrieve context
            index = indices.get(gs_id)
            if index and index.chunks:
                retrieved = index.retrieve(question_embeddings[i], top_k=top_k)
                context_hits += 1
            else:
                retrieved = []
                context_misses += 1

            if retrieved:
                # RAG: call reader with context
                resp = call_rag_reader(question, retrieved, model_key)
            else:
                # Fallback: zero-shot (no context available)
                from scripts.evaluate_baseline import call_llm_with_retry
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
                "[%d/%d] primary=%.3f, cost=$%.4f, ctx=%d/%d, errors=%d",
                i + 1,
                len(qa_pairs),
                running_primary,
                cost,
                context_hits,
                context_hits + context_misses,
                sum(1 for r in results if r.error),
            )

    logger.info(
        "Context coverage: %d/%d questions had document context (%.1f%%)",
        context_hits,
        len(qa_pairs),
        100 * context_hits / len(qa_pairs) if qa_pairs else 0,
    )
    return results


def save_rag_results(
    results: list[EvalResult],
    method: str,
    model_key: str,
    aggregated: dict[str, Any],
    cost_usd: float,
    args: argparse.Namespace,
    index_stats: dict[str, Any],
) -> Path:
    """Save RAG evaluation results to JSON."""
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    config = MODEL_CONFIGS[model_key]
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")

    output = {
        "metadata": {
            "method": method,
            "reader_model": config["display_name"],
            "reader_model_id": config["model_id"],
            "provider": config["provider"],
            "embedding_model": EMBEDDING_MODEL,
            "chunk_size": args.chunk_size,
            "chunk_overlap": args.overlap,
            "top_k": args.top_k,
            "timestamp": timestamp,
            "total_qa_pairs": len(results),
            "cost_usd": cost_usd,
            "dry_run": args.dry_run,
            "task_filter": args.task,
            "limit": args.limit,
            **index_stats,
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

    filename = f"rag_{method}_{model_key}.json"
    outpath = RESULTS_DIR / filename
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2, ensure_ascii=False)

    logger.info("Results saved to %s", outpath)
    return outpath


# ---------------------------------------------------------------------------
# GraphRAG evaluation
# ---------------------------------------------------------------------------

GRAPHRAG_SYSTEM_PROMPT = (
    "You are answering questions about Gold Standard carbon credit projects. "
    "Use the provided structured knowledge graph data and document excerpts to answer. "
    "The knowledge graph contains verified facts about project organizations, "
    "methodologies, emission reductions, credit issuances, and events.\n\n"
    "Answer concisely and precisely. Follow these formatting rules:\n"
    "- For Yes/No questions, answer only 'Yes' or 'No'.\n"
    "- For numeric answers, respond with just the number (include units only if asked).\n"
    "- For list answers, respond with a JSON array, e.g. [\"item1\", \"item2\"].\n"
    "- For text answers, be direct and factual. Do not add explanations unless asked.\n"
    "- If the answer is a count, respond with just the integer.\n"
)


def build_graphrag_prompt(
    question: str,
    kg_context: str,
    retrieved_chunks: Optional[list[tuple[str, float]]] = None,
) -> str:
    """Build prompt with KG context and optionally document chunks."""
    parts = []

    if kg_context:
        parts.append(f"=== Knowledge Graph Data ===\n{kg_context}")

    if retrieved_chunks:
        doc_parts = []
        for i, (chunk, score) in enumerate(retrieved_chunks, 1):
            doc_parts.append(f"--- Excerpt {i} ---\n{chunk}")
        parts.append(f"\n=== Document Excerpts ===\n" + "\n\n".join(doc_parts))

    context = "\n\n".join(parts)
    return f"{context}\n\n---\nQuestion: {question}"


def call_graphrag_reader(
    question: str,
    kg_context: str,
    retrieved_chunks: Optional[list[tuple[str, float]]] = None,
    model_key: str = DEFAULT_READER,
) -> LLMResponse:
    """Call reader LLM with KG context (and optionally doc chunks)."""
    import openai

    config = MODEL_CONFIGS[model_key]
    user_prompt = build_graphrag_prompt(question, kg_context, retrieved_chunks)

    client = openai.OpenAI()
    t0 = time.monotonic()
    try:
        token_param = (
            "max_completion_tokens" if "gpt-5" in config["model_id"] else "max_tokens"
        )
        response = client.chat.completions.create(
            model=config["model_id"],
            **{token_param: 512},
            messages=[
                {"role": "system", "content": GRAPHRAG_SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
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
    except Exception as e:
        latency = (time.monotonic() - t0) * 1000
        return LLMResponse(
            text="",
            input_tokens=0,
            output_tokens=0,
            latency_ms=latency,
            error=str(e),
        )


def run_graphrag_evaluation(
    qa_pairs: list[dict],
    kg_contexts: dict[str, str],
    indices: dict[str, ProjectIndex],
    model_key: str = DEFAULT_READER,
    top_k: int = DEFAULT_TOP_K,
    dry_run: bool = False,
    hybrid: bool = False,
) -> list[EvalResult]:
    """Run GraphRAG or Hybrid evaluation."""
    method_name = "Hybrid" if hybrid else "GraphRAG"
    logger.info(
        "Starting %s evaluation: reader=%s, qa_pairs=%d, dry_run=%s",
        method_name,
        MODEL_CONFIGS[model_key]["display_name"],
        len(qa_pairs),
        dry_run,
    )

    # Pre-compute question embeddings for hybrid retrieval
    if hybrid and not dry_run and indices:
        questions = [qa["question"] for qa in qa_pairs]
        logger.info("Embedding %d questions for hybrid retrieval...", len(questions))
        question_embeddings = get_embeddings_batch(questions)
    else:
        question_embeddings = [[] for _ in qa_pairs]

    results: list[EvalResult] = []
    kg_hits = 0
    doc_hits = 0

    for i, qa in enumerate(qa_pairs):
        qa_id = qa["id"]
        question = qa["question"]
        gold = qa["answer"]
        answer_type = qa["answer_type"]
        task = qa["task"]
        subtask = qa.get("subtask")
        difficulty = qa["difficulty"]
        gs_id = qa["project_gs_id"]

        if dry_run:
            predicted = gold
            resp = LLMResponse(
                text=gold,
                input_tokens=len(question.split()) * 4,
                output_tokens=len(gold.split()) * 2,
                latency_ms=0.0,
            )
            kg_hits += 1
        else:
            # Get KG context
            kg_ctx = kg_contexts.get(gs_id, "")
            if kg_ctx:
                kg_hits += 1

            # For hybrid, also retrieve document chunks
            retrieved = None
            if hybrid:
                index = indices.get(gs_id)
                if index and index.chunks and question_embeddings[i]:
                    retrieved = index.retrieve(question_embeddings[i], top_k=top_k)
                    doc_hits += 1

            if kg_ctx or retrieved:
                resp = call_graphrag_reader(
                    question, kg_ctx, retrieved, model_key
                )
            else:
                # Fallback: zero-shot
                from scripts.evaluate_baseline import call_llm_with_retry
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

        if (i + 1) % 50 == 0 or (i + 1) == len(qa_pairs):
            running_primary = sum(
                r.scores.get("primary", 0) for r in results
            ) / len(results)
            total_in = sum(r.input_tokens for r in results)
            total_out = sum(r.output_tokens for r in results)
            cost = compute_cost(total_in, total_out, model_key)
            logger.info(
                "[%d/%d] primary=%.3f, cost=$%.4f, kg=%d, docs=%d, errors=%d",
                i + 1,
                len(qa_pairs),
                running_primary,
                cost,
                kg_hits,
                doc_hits,
                sum(1 for r in results if r.error),
            )

    logger.info(
        "%s coverage: KG=%d/%d, Docs=%d/%d",
        method_name,
        kg_hits,
        len(qa_pairs),
        doc_hits,
        len(qa_pairs),
    )
    return results


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="CarbonBench RAG evaluation",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python scripts/evaluate_rag.py --method naive --limit 10 --dry-run
  python scripts/evaluate_rag.py --method naive --task T1
  python scripts/evaluate_rag.py --method naive
  python scripts/evaluate_rag.py --method graphrag
        """,
    )
    parser.add_argument(
        "--method",
        choices=["naive", "graphrag", "hybrid"],
        default="naive",
        help="RAG method: naive (doc chunks), graphrag (KG context), hybrid (both)",
    )
    parser.add_argument(
        "--model",
        choices=list(MODEL_CONFIGS.keys()),
        default=DEFAULT_READER,
        help=f"Reader model (default: {DEFAULT_READER})",
    )
    parser.add_argument(
        "--task",
        choices=["T1", "T2", "T3"],
        default=None,
        help="Filter by task (default: all)",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit to first N QA pairs",
    )
    parser.add_argument(
        "--top-k",
        type=int,
        default=DEFAULT_TOP_K,
        help=f"Number of chunks to retrieve (default: {DEFAULT_TOP_K})",
    )
    parser.add_argument(
        "--chunk-size",
        type=int,
        default=DEFAULT_CHUNK_SIZE,
        help=f"Chunk size in chars (default: {DEFAULT_CHUNK_SIZE})",
    )
    parser.add_argument(
        "--overlap",
        type=int,
        default=DEFAULT_CHUNK_OVERLAP,
        help=f"Chunk overlap in chars (default: {DEFAULT_CHUNK_OVERLAP})",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Preview without API calls (uses gold answer)",
    )
    parser.add_argument(
        "--rebuild-index",
        action="store_true",
        help="Force re-embedding of all documents",
    )
    parser.add_argument(
        "--test-file",
        type=str,
        default=str(CARBONBENCH_DIR / "carbonbench_test.jsonl"),
        help="Path to test JSONL file",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Validate API key
    if not args.dry_run and not os.environ.get("OPENAI_API_KEY"):
        logger.error("OPENAI_API_KEY not set")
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
        logger.error("No QA pairs loaded.")
        sys.exit(1)

    # Get unique project IDs
    project_ids = sorted(set(qa["project_gs_id"] for qa in qa_pairs))
    logger.info("Unique projects in test set: %d", len(project_ids))

    if args.method == "naive":
        # ── Phase 1: Build document indices ──
        logger.info("=== Phase 1: Building document indices ===")
        indices: dict[str, ProjectIndex] = {}
        total_chunks = 0
        projects_with_docs = 0
        projects_without_docs = 0

        for j, gs_id in enumerate(project_ids):
            logger.info(
                "[%d/%d] Indexing %s...", j + 1, len(project_ids), gs_id
            )
            if args.dry_run:
                # Skip embedding in dry-run
                indices[gs_id] = ProjectIndex(
                    gs_id=gs_id, chunks=["dummy"], embeddings=[[0.0]], chunk_count=1
                )
                projects_with_docs += 1
            else:
                idx = build_project_index(
                    gs_id,
                    chunk_size=args.chunk_size,
                    overlap=args.overlap,
                    force_rebuild=args.rebuild_index,
                )
                indices[gs_id] = idx
                total_chunks += idx.chunk_count
                if idx.chunk_count > 0:
                    projects_with_docs += 1
                else:
                    projects_without_docs += 1
                    logger.warning("No documents found for %s", gs_id)

        logger.info(
            "Index complete: %d projects (%d with docs, %d without), %d total chunks",
            len(project_ids),
            projects_with_docs,
            projects_without_docs,
            total_chunks,
        )

        index_stats = {
            "total_projects": len(project_ids),
            "projects_with_docs": projects_with_docs,
            "projects_without_docs": projects_without_docs,
            "total_chunks": total_chunks,
            "avg_chunks_per_project": (
                round(total_chunks / projects_with_docs, 1)
                if projects_with_docs
                else 0
            ),
        }

        # ── Phase 2: RAG Evaluation ──
        logger.info("=== Phase 2: RAG Evaluation ===")
        results = run_rag_evaluation(
            qa_pairs,
            indices,
            model_key=args.model,
            top_k=args.top_k,
            dry_run=args.dry_run,
        )

    elif args.method in ("graphrag", "hybrid"):
        # ── Phase 1: Load KG context ──
        logger.info("=== Phase 1: Loading KG context ===")
        kg_contexts: dict[str, str] = {}
        projects_with_kg = 0
        projects_without_kg = 0

        for gs_id in project_ids:
            kg_file = RAG_CACHE_DIR / f"{gs_id}_kg.json"
            if kg_file.exists():
                try:
                    with open(kg_file) as f:
                        kg_data = json.load(f)
                    ctx = kg_data.get("context_text", "")
                    if ctx.strip():
                        kg_contexts[gs_id] = ctx
                        projects_with_kg += 1
                    else:
                        projects_without_kg += 1
                except (json.JSONDecodeError, OSError):
                    projects_without_kg += 1
            else:
                projects_without_kg += 1

        logger.info(
            "KG context loaded: %d/%d projects have KG data",
            projects_with_kg,
            len(project_ids),
        )

        # For hybrid, also build Naive RAG indices
        indices: dict[str, ProjectIndex] = {}
        total_chunks = 0
        projects_with_docs = 0
        projects_without_docs = 0

        if args.method == "hybrid":
            logger.info("=== Phase 1b: Building document indices for hybrid ===")
            for j, gs_id in enumerate(project_ids):
                if args.dry_run:
                    indices[gs_id] = ProjectIndex(
                        gs_id=gs_id,
                        chunks=["dummy"],
                        embeddings=[[0.0]],
                        chunk_count=1,
                    )
                    projects_with_docs += 1
                else:
                    idx = build_project_index(
                        gs_id,
                        chunk_size=args.chunk_size,
                        overlap=args.overlap,
                        force_rebuild=args.rebuild_index,
                    )
                    indices[gs_id] = idx
                    total_chunks += idx.chunk_count
                    if idx.chunk_count > 0:
                        projects_with_docs += 1
                    else:
                        projects_without_docs += 1

        index_stats = {
            "total_projects": len(project_ids),
            "projects_with_kg": projects_with_kg,
            "projects_without_kg": projects_without_kg,
            "projects_with_docs": projects_with_docs,
            "projects_without_docs": projects_without_docs,
            "total_chunks": total_chunks,
        }

        # ── Phase 2: GraphRAG / Hybrid Evaluation ──
        logger.info("=== Phase 2: %s Evaluation ===", args.method.upper())
        results = run_graphrag_evaluation(
            qa_pairs,
            kg_contexts=kg_contexts,
            indices=indices if args.method == "hybrid" else {},
            model_key=args.model,
            top_k=args.top_k,
            dry_run=args.dry_run,
            hybrid=args.method == "hybrid",
        )

    else:
        logger.error("Unknown method: %s", args.method)
        sys.exit(1)

    # ── Phase 3: Aggregate & Save ──
    aggregated = aggregate_scores(results)

    total_in = sum(r.input_tokens for r in results)
    total_out = sum(r.output_tokens for r in results)
    cost = compute_cost(total_in, total_out, args.model)

    # Add embedding cost estimate
    if not args.dry_run and args.method == "naive":
        # text-embedding-3-small: $0.02 / 1M tokens
        est_embed_tokens = total_chunks * 400  # rough: 400 tokens per chunk
        est_embed_tokens += len(qa_pairs) * 50  # question embeddings
        embed_cost = (est_embed_tokens / 1_000_000) * 0.02
        cost += round(embed_cost, 4)

    print_summary(args.model, aggregated, cost)

    outpath = save_rag_results(
        results,
        method=args.method,
        model_key=args.model,
        aggregated=aggregated,
        cost_usd=cost,
        args=args,
        index_stats=index_stats if args.method == "naive" else {},
    )

    logger.info("RAG evaluation complete. Results: %s", outpath)


if __name__ == "__main__":
    main()
