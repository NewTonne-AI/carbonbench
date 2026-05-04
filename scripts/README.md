# CarbonBench evaluation scripts

## Standalone (run from this repository)

| Script | Purpose |
|---|---|
| `evaluate_v3.py` | Main evaluation entry point — multi-reader + CoT + self-consistency + tool-use + context variants |
| `evaluate_baseline.py` | Reader-only baseline (no retrieval) |
| `judge_all_tasks.py` | LLM-judge pipeline (Opus 4.7 by default) |
| `score_t2.py` | T2 metric composite + decomposition |
| `generate_qa_t1.py` | Regenerate T1 questions from PDDs |
| `generate_qa_t2.py` | Regenerate T2 questions from KG context |
| `generate_t2_gold_annotations.py` | Manual-annotation helper for T2 gold subset |

These scripts use only public Python packages (see `requirements.txt`)
and external API calls (Anthropic, OpenAI, Google Gemini). API keys are
read from environment variables — see each script's `--help`.

## Backend-dependent (require gs-tracker companion repo)

| Script | Backend module |
|---|---|
| `evaluate_rag.py` | `app.core.database`, `app.parsing.*` (PostgreSQL + native PDF pipeline for hybrid retrieval) |
| `evaluate_parser_accuracy.py` | `app.parsing.mr_regex_parser` (parser unit test against gold extraction) |

These are kept here for completeness and to document the full pipeline
that produced the headline numbers in the paper. To run them, the
companion gs-tracker backend (release pending — see paper §A.2) provides
the parsing and KG layers. Standalone evaluation of the leaderboard does
NOT require these two scripts.
