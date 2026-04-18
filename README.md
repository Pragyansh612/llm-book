# Building LLMs from Scratch — Automated eBook Pipeline

Converts the YouTube playlist into a cited, reproducible technical book.

## Quick Start

```bash
cp .env.example .env       # add your ANTHROPIC_API_KEY
make fetch                  # Stage 1: fetch transcripts
make clean                  # Stage 2: clean ASR noise
make chunk                  # Stage 3: chunk and index
make extract                # Stage 4: extract structure (LLM)
make validate               # Inspect extraction quality before generating
make generate               # Stage 5: generate chapters (LLM)
make build                  # Stage 6: assemble + render PDF
make evaluate               # Compute citation coverage + manual sample
```

Run all stages in order:
```bash
make all
```

## Reproducibility

- Pin model in config.yaml (`api_model`)  
- All LLM calls use `temperature: 0`  
- Pipeline is idempotent — safe to resume at any stage  
- Book state snapshots in `data/book_state_snapshots/`

## Outputs

- `output/manuscript.md` — full book in Markdown  
- `output/book.pdf` — rendered PDF  
- `output/evaluation_report.json` — citation coverage metrics  
- `output/citation_index.md` — full citation appendix  
# llm-book
