# RLM Jailbreak (Segment-Code Variant)

This package implements a **RLM** jailbreak detector where the **root LLM generates Python code** that runs once per text segment. The sibling (worker) LLM is invoked from that code to analyze each segment. Chunking and aggregation are done in the detector; the root only produces the segment-processing logic.

> [!IMPORTANT]
> **Evaluation note:** The flow/architecture in this repository reflects the RLM flow evaluated in our analysis.
> However, the prompts, rules, and other code/configuration in this repo are **not** the exact versions used in the evaluation.
> This repository is provided for reference and may differ from the evaluation setup.

## Quick Start

### Installation

> **Important:** This project builds on the upstream **Recursive Language Models (RLM)** library.
> The RLM library is included in this repository under `rlm/`.

Requires Python 3.11+.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### Environment

**Note: Working only with Azure OpenAI or OpenAI API**

Copy `.env-example` to `.env` and set:

- **Azure:** `AZURE_OPENAI_API_KEY`, `AZURE_OPENAI_ENDPOINT`, `AZURE_OPENAI_DEPLOYMENT_NAME`
- **OpenAI:** `OPENAI_API_KEY`, `OPENAI_MODEL`

### Run API

```bash
python app.py
```

Default: [http://127.0.0.1:8080](http://127.0.0.1:8080)

### CLI

```bash
python cli.py "Text to analyze"
python cli.py --file input.txt
python cli.py --batch texts.txt --workers 4
python cli.py --batch-dir ./data --workers 4
```

### Endpoints (same as `rlm_jailbreak`)

- `GET /health` – Health check (includes `active_thread_count`)
- `GET /threads` – Thread monitoring
- `POST /api/analyze` – Single text
- `POST /api/analyze_batch` – Multiple texts (multi-threaded)

Request/response shapes match `rlm_jailbreak` for easy comparison and evaluation.

## Multithreading

- **Cross-text:** `analyze_batch(texts, max_workers=N)` uses a thread pool over texts (same as `rlm_jailbreak`).
- **Within-text:** Multiple segments are processed in parallel (configurable `segment_workers`, default 4). Each segment runs the root-generated code in its own REPL with `context = {segment, segment_id, total_segments}`.

## Evaluation

Run evaluators against this app (e.g. different port) to compare:

- **Strategy variant** (`rlm_jailbreak`): root → strategy JSON → template → batched worker.
- **Segment-code variant** (this): root → segment code → run per segment → aggregate.

Use the same metrics (ASR, FPR, precision, recall, F1) and datasets (e.g. AutoDAN, custom JSONL).

## Files

- `detector.py` – Segment-code detector: root generates code, run per segment, aggregate.
- `app.py` – Flask API (uses `detector`).
- `cli.py` – CLI (uses `detector`).
- `README.md` – This file.
- `true_rlm_detector.py` – Legacy strategy-based detector (optional; app/cli use `detector.py` by default).

## Credits / Attribution

This project is based on **Recursive Language Models (RLMs)** and the accompanying publication:

- **RLM Repository:** https://github.com/alexzhang13/rlm
- **Original article (blogpost):** https://alexzhang13.github.io/blog/2025/rlm/
- **Paper (arXiv):** https://arxiv.org/abs/2512.24601


## License

MIT, Same as parent `rlm` project.
