.PHONY: all fetch clean chunk extract validate generate build evaluate verify ci-check clean-output

PIPELINE=cd pipeline &&

all: fetch clean chunk extract validate generate evaluate verify build

fetch:
	$(PIPELINE) python 1_fetch_transcripts.py

clean:
	$(PIPELINE) python 2_clean_transcripts.py

chunk:
	$(PIPELINE) python 3_chunk_and_index.py

extract:
	$(PIPELINE) python 4_extract_structure.py

validate:
	$(PIPELINE) python validate_extractions.py

generate:
	$(PIPELINE) python 5_generate_chapters.py

build:
	$(PIPELINE) python 6_build_book.py

evaluate:
	$(PIPELINE) python evaluate.py

verify:
	$(PIPELINE) python 7_verify_grounding.py

ci-check:
	$(PIPELINE) python validate_extractions.py && \
	python evaluate.py && \
	python 7_verify_grounding.py

# Run first 3 videos only eval before full scale
eval-subset:
	@echo "Run evaluate.py after generating first 3 chapters to check quality."
	$(PIPELINE) python evaluate.py

clean-output:
	@echo "WARNING: This deletes all generated outputs. Are you sure? (ctrl+c to cancel)"
	@sleep 3
	rm -f data/structured/*.json data/chapters/*.json
	rm -f data/chunks.jsonl data/book_state.json
	rm -f data/book_state_snapshots/*.json
	rm -f output/*
	echo '{"terms_defined": {}, "concepts_introduced": [], "chapters_completed": []}' > data/book_state.json
	touch data/chunks.jsonl

reset-raw:
	@echo "Deletes raw + clean transcripts. Only use if you want to re-fetch."
	@sleep 3
	rm -f data/raw_transcripts/*.json data/clean_transcripts/*.json
