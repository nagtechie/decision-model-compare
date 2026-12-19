# decision-model-compare

Side-by-side benchmark harness for comparing **Google's Gemini Decisions API** (`gemini-decision-2`) and **OpenAI's Decisions API** (`gpt-6-luna`) on identical test cases (`boolean`, `choice`, and `score` questions).

Managed with **`uv`**.

## Quick Start

### 1. Install dependencies
```bash
uv sync
```

### 2. Try an offline dry run (no API keys required)
```bash
uv run decision-model-compare --dry-run
```

### 3. Add your API keys
Copy `.env.example` to `.env` (gitignored) and fill in one or both keys:
```bash
cp .env.example .env
```

```dotenv
GEMINI_API_KEY=your_gemini_key_here
OPENAI_API_KEY=your_openai_key_here
```

- **Gemini API key** (free prototyping tier): https://aistudio.google.com/apikey
- **OpenAI API key**: https://platform.openai.com/api-keys

*(Alternatively, export `GEMINI_API_KEY` / `OPENAI_API_KEY` in your shell—`.env` is optional.)*

### 4. Run the live comparison
```bash
# Run the live comparison on text scenarios
uv run decision-model-compare --save results/latest.json

# Run the live comparison on 6 realistic image scenarios + generate visual HTML report
uv run decision-model-compare \
  --dataset datasets/image_scenarios.json \
  --save results/image_latest.json \
  --html results/image_report.html

# Run only one provider or specific test cases
uv run decision-model-compare --providers gemini
uv run decision-model-compare --cases support_refund_defect ambiguous_edge_case

# Control image resolution/detail or override models
uv run decision-model-compare --dataset datasets/image_scenarios.json --image-resolution medium --image-detail low
uv run decision-model-compare --providers gemini --gemini-model gemini-decision-1
```

## What It Measures

| Metric | Meaning |
| :--- | :--- |
| **Bool Acc** | Classification accuracy on yes/no questions (`noul` vs `predicate`) at `p >= 0.5` |
| **Brier ↓** | Probability calibration error on yes/no questions (`mean((p - y)^2)` — lower is better) |
| **Choice Acc** | Top-1 accuracy on mutually exclusive multi-class routing questions |
| **Score MAE ↓** | Mean absolute error between predicted expected rubric score and expected level index |
| **Latency avg / p95** | Wall-clock API round-trip latency per case (ms) |
| **Tokens & Est. Cost** | Input tokens, cached input tokens (OpenAI), and estimated USD cost |

## Customizing Test Cases

Edit [`datasets/sample_cases.json`](datasets/sample_cases.json) or pass your own JSON file with `--dataset path/to/cases.json`. Each case evaluates a single shared `input` against any mix of `boolean`, `choice`, and `score` questions, automatically translated into each provider's native schema:

- **Gemini (`v1beta` `client.decisions.create`)**: `noul` + `criteria`, `choice` + `criteria` dict, `score` + `criteria` list
- **OpenAI (`POST /v1/decisions` `client.decisions.create`)**: `predicate`, `choice` + `choices`, `score` + `levels`

## Running Tests

```bash
uv run pytest -v
```
