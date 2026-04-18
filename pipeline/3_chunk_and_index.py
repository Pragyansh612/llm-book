#!/usr/bin/env python3
"""Stage 3: Chunk clean transcripts into timed windows and write chunks.jsonl."""

import json
import os
from datetime import datetime

from utils import load_config, load_video_ids, format_timestamp

CLEAN_DIR = "data/clean_transcripts"
CHUNKS_FILE = "data/chunks.jsonl"


def chunk_transcript(segments, video_id, playlist_index, chunk_size_s, overlap_s):
    """
    Slide a window over transcript segments.
    Each chunk = all segments whose start time falls in [window_start, window_start + chunk_size].
    Windows advance by (chunk_size - overlap) seconds.
    """
    if not segments:
        return []

    total_duration = segments[-1]["start"] + segments[-1].get("duration", 0)
    step = chunk_size_s - overlap_s
    chunks = []
    chunk_index = 0
    window_start = 0.0

    while window_start < total_duration:
        window_end = window_start + chunk_size_s
        window_segments = [
            s for s in segments
            if window_start <= s["start"] < window_end
        ]

        if window_segments:
            text = " ".join(s["text"] for s in window_segments if s["text"].strip())
            if text.strip():
                chunk_id = f"v{playlist_index+1:02d}_c{chunk_index+1:03d}"
                chunks.append({
                    "chunk_id": chunk_id,
                    "video_id": video_id,
                    "playlist_index": playlist_index,
                    "chunk_index": chunk_index,
                    "start_time": window_segments[0]["start"],
                    "end_time": window_segments[-1]["start"] + window_segments[-1].get("duration", 0),
                    "start_timestamp": format_timestamp(window_segments[0]["start"]),
                    "end_timestamp": format_timestamp(
                        window_segments[-1]["start"] + window_segments[-1].get("duration", 0)
                    ),
                    "text": text,
                    "segment_count": len(window_segments),
                    "word_count": len(text.split())
                })
                chunk_index += 1

        window_start += step

    return chunks


def main():
    config = load_config()
    chunk_size = config["chunk_size_seconds"]
    overlap = config["chunk_overlap_seconds"]

    # Idempotent check — only skip individual videos already in chunks.jsonl
    existing_video_ids = set()
    if os.path.exists(CHUNKS_FILE):
        with open(CHUNKS_FILE) as f:
            for line in f:
                if line.strip():
                    chunk = json.loads(line)
                    existing_video_ids.add(chunk["video_id"])

    video_ids = load_video_ids()

    total_chunks = 0
    processed = skipped = 0

    with open(CHUNKS_FILE, "a") as out_f:
        for playlist_index, video_id in enumerate(video_ids):
            clean_path = os.path.join(CLEAN_DIR, f"{video_id}.json")

            if not os.path.exists(clean_path):
                print(f"v{playlist_index+1:02d} {video_id} — no clean file, skip")
                continue

            if video_id in existing_video_ids:
                print(f"v{playlist_index+1:02d} {video_id} — skip (already chunked)")
                skipped += 1
                continue

            with open(clean_path) as f:
                data = json.load(f)

            segments = data["transcript"]
            chunks = chunk_transcript(segments, video_id, playlist_index, chunk_size, overlap)

            for chunk in chunks:
                out_f.write(json.dumps(chunk) + "\n")

            total_chunks += len(chunks)
            processed += 1
            print(f"v{playlist_index+1:02d} {video_id} — {len(chunks)} chunks "
                  f"({chunk_size}s window, {overlap}s overlap)")

    print(f"\nStage 3 done. Processed={processed} Skipped={skipped} "
          f"New chunks={total_chunks}")

    # Summary stats
    all_chunks = []
    with open(CHUNKS_FILE) as f:
        for line in f:
            if line.strip():
                all_chunks.append(json.loads(line))
    print(f"Total chunks in index: {len(all_chunks)}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
