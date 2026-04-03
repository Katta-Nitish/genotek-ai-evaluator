# 🧬 GenoTek Candidate Evaluator

A ruthless, AI-powered technical screening tool that separates real engineers from buzzword merchants — locally, privately, and brutally fast.

---

## What It Does

GenoTek Candidate Evaluator runs two layers of analysis on a candidate's written answer:

1. **AI Slop Detector** — Computes cosine similarity between the candidate's text and a "generic AI baseline" sentence using a local sentence-transformer model. A score above 65% triggers a warning flag.
2. **LLM Grader** — Sends the answer to a locally running `deepseek-r1:8b` model (via Ollama) with a structured prompt. Returns a score, tier, and one-sentence verdict.

Everything runs **100% locally** — no API keys, no data leaving your machine.

---

## Scoring Tiers

| Tier | Meaning |
|---|---|
| **Fast-Track** | Strong technical depth, specific details, real problem-solving |
| **Standard** | Decent answer, worth interviewing |
| **Review** | Vague or thin — needs a second look |
| **Reject** | Buzzword soup, generic AI text, or zero substance |

> Automatic `Reject` is triggered if the answer contains words like *synergy*, *delve*, or *tapestry*.

---

## Tech Stack

| Component | Library |
|---|---|
| Local LLM inference | [`llama-index-llms-ollama`](https://docs.llamaindex.ai/en/stable/examples/llm/ollama/) |
| Structured output parsing | `llama-index` `PydanticOutputParser` |
| Embedding model | [`sentence-transformers`](https://www.sbert.net/) (`all-MiniLM-L6-v2`) |
| Similarity scoring | `scikit-learn` cosine similarity |
| Schema validation | `pydantic` |

---

## Prerequisites

### 1. Install Ollama and pull the model

```bash
# Install Ollama: https://ollama.com
ollama pull deepseek-r1:8b
```

### 2. Install Python dependencies

```bash
pip install llama-index llama-index-llms-ollama sentence-transformers scikit-learn pydantic
```

---

## Usage

### Run the built-in demo

```bash
python evaluator.py
```

This runs two pre-loaded applicants through the full pipeline — one buzzword-filled, one genuinely technical — and prints results to stdout.

### Integrate into your own script

```python
from evaluator import grade_applicant

grade_applicant(
    name="Jane Doe",
    applicant_text="I debugged a memory leak in a Django app by profiling with memory_profiler and tracing it to an unbounded cache in a custom middleware. Fixed it in 2 hours, dropped RSS from 1.2GB to 340MB."
)
```

---

## Example Output

```
=============================================
Evaluating: Applicant 2 (The Real Coder)
=============================================
[SYSTEM FLAG] Similarity to generic AI baseline: 12.43%

Generating LLM evaluation...
{
  "score_out_of_100": 84,
  "tier": "Fast-Track",
  "reasoning": "Demonstrates real debugging instinct — specific tools, a concrete pivot, and a measurable outcome."
}
```

---

## Configuration

You can tweak the following directly in `evaluator.py`:

| Parameter | Location | Default | Description |
|---|---|---|---|
| LLM model | `Ollama(model=...)` | `deepseek-r1:8b` | Swap for any Ollama-compatible model |
| Request timeout | `request_timeout` | `120.0s` | Increase for slower hardware |
| AI similarity threshold | `if ai_match_percent > 65.0` | `65.0` | Threshold for the AI-text warning flag |
| Embedding model | `SentenceTransformer(...)` | `all-MiniLM-L6-v2` | Swap for a larger model for better accuracy |

---

## Privacy

No data is sent to external APIs. The LLM runs via Ollama on `localhost`, and the embedding model is downloaded once and runs entirely in-process. Safe for screening sensitive or proprietary candidate submissions.
