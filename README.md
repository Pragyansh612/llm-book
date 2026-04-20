# Building LLMs from Scratch — Automated eBook Pipeline

Converts the YouTube playlist into a cited, reproducible technical book with explicit grounding checks.

Playlist: `https://www.youtube.com/watch?v=Xpr8D6LeAtw&list=PLPTV0NXA_ZSgsLAr8YCgCwhPIJNNtexWu`

## Environment

- Python `3.12` (see `.python-version`)
- Install dependencies from `requirements-lock.txt` for deterministic runs
- `pandoc` + LaTeX engine (`xelatex` preferred, `pdflatex` fallback)

## Quick Start

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements-lock.txt
cp .env.example .env         # add your GEMINI_API_KEY

make fetch                  # Stage 1: fetch transcripts
make clean                  # Stage 2: clean ASR noise
make chunk                  # Stage 3: chunk and index
make extract                # Stage 4: extract structure (LLM)
make validate               # Inspect extraction quality before generating
make generate               # Stage 5: generate chapters (LLM)
make evaluate               # Compute citation coverage + manual sample
make verify                 # Stage 7: sentence-level grounding verification
make build                  # Stage 8: assemble + render PDF + run manifest
```

Run all stages in order:
```bash
make all
```

## Reproducibility

- Pinned Python/tooling versions (`.python-version`, `requirements-lock.txt`)
- Model and generation parameters pinned in `config.yaml` (`api_model`, `temperature: 0`)
- Deterministic evaluation sampling (`eval_random_seed` in `config.yaml`)
- Pipeline is idempotent and resumable stage-by-stage
- Book state snapshots in `data/book_state_snapshots/`
- Build manifest with checksums in `output/run_manifest.json`

## Grounding / No-Hallucination Gates

- Extraction schema enforces `source_chunks` provenance
- Evaluation checks citation coverage + citation integrity (IDs resolve to chunk index)
- `make verify` runs sentence-level grounding checks and fails on:
  - missing citations for substantive sentences
  - invalid citation IDs
  - weak claim-to-evidence lexical support (`grounding_min_support_ratio`)

## Outputs

- `output/manuscript.md` — full book in Markdown  
- `output/book.pdf` — rendered PDF  
- `output/evaluation_report.json` — citation coverage metrics  
- `output/grounding_report.json` — grounding verdicts and violations
- `output/citation_index.md` — full citation appendix
- `output/run_manifest.json` — artifact checksums + commit/config fingerprint
