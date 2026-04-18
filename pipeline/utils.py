"""Shared utilities for all pipeline stages."""

import json
import os
import time
import yaml
from datetime import datetime


def load_config():
    with open("config.yaml") as f:
        return yaml.safe_load(f)


def log_failure(video_id, stage, error, failures_log="logs/failures.jsonl"):
    entry = {
        "video_id": video_id,
        "stage": stage,
        "error": str(error),
        "timestamp": datetime.utcnow().isoformat()
    }
    with open(failures_log, "a") as f:
        f.write(json.dumps(entry) + "\n")
    print(f"  [FAIL] {video_id} @ {stage}: {error}")


def with_retry(fn, attempts=3, backoff_base=2):
    """Call fn with exponential backoff retry."""
    last_error = None
    for attempt in range(attempts):
        try:
            return fn()
        except Exception as e:
            last_error = e
            if attempt < attempts - 1:
                wait = backoff_base ** attempt
                print(f"  [RETRY] attempt {attempt+1} failed, waiting {wait}s: {e}")
                time.sleep(wait)
    raise last_error


def load_chunks_for_video(video_id, chunks_path="data/chunks.jsonl"):
    """Load all chunks belonging to a specific video."""
    chunks = []
    if not os.path.exists(chunks_path):
        return chunks
    with open(chunks_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            if chunk["video_id"] == video_id:
                chunks.append(chunk)
    return chunks


def load_all_chunks(chunks_path="data/chunks.jsonl"):
    """Load all chunks as dict keyed by chunk_id."""
    chunks = {}
    if not os.path.exists(chunks_path):
        return chunks
    with open(chunks_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            chunk = json.loads(line)
            chunks[chunk["chunk_id"]] = chunk
    return chunks


def load_video_ids():
    with open("data/video_ids.json") as f:
        return json.load(f)


def load_book_state():
    path = "data/book_state.json"
    if os.path.exists(path):
        with open(path) as f:
            return json.load(f)
    return {"terms_defined": {}, "concepts_introduced": [], "chapters_completed": []}


def save_book_state(state, chapter_number=None):
    """Save book state. If chapter_number given, also save snapshot."""
    with open("data/book_state.json", "w") as f:
        json.dump(state, f, indent=2)
    if chapter_number is not None:
        snapshot_path = f"data/book_state_snapshots/book_state_ch{chapter_number:02d}.json"
        with open(snapshot_path, "w") as f:
            json.dump(state, f, indent=2)


def format_timestamp(seconds):
    """Convert seconds float to MM:SS string."""
    m = int(seconds) // 60
    s = int(seconds) % 60
    return f"{m:02d}:{s:02d}"
