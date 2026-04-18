#!/usr/bin/env python3
"""Stage 1: Fetch transcripts from YouTube playlist."""

import json
import os
import subprocess
from datetime import datetime

from youtube_transcript_api import YouTubeTranscriptApi
from youtube_transcript_api._errors import TranscriptsDisabled, NoTranscriptFound
from utils import load_config, log_failure

RAW_DIR = "data/raw_transcripts"


def get_playlist_video_ids(playlist_url):
    print(f"Fetching playlist metadata: {playlist_url}")
    result = subprocess.run(
        ["yt-dlp", "--flat-playlist", "-J", "--no-warnings", playlist_url],
        capture_output=True, text=True
    )
    if result.returncode != 0:
        raise RuntimeError(f"yt-dlp failed: {result.stderr}")

    data = json.loads(result.stdout)
    entries = data.get("entries", [])
    video_ids = []
    titles = {}
    for entry in entries:
        if entry and entry.get("id"):
            vid = entry["id"]
            video_ids.append(vid)
            titles[vid] = entry.get("title", "Unknown Title")

    print(f"Found {len(video_ids)} videos")
    return video_ids, titles


def fetch_transcript(video_id):
    """Fetch transcript using new youtube-transcript-api interface."""
    ytt = YouTubeTranscriptApi()
    
    try:
        # New API: instantiate first, then call fetch
        transcript_list = ytt.list(video_id)
        
        # Try English first
        try:
            transcript = transcript_list.find_manually_created_transcript(['en'])
        except Exception:
            try:
                transcript = transcript_list.find_generated_transcript(['en'])
            except Exception:
                # Take whatever is available and translate
                transcript = transcript_list.find_generated_transcript(
                    [t.language_code for t in transcript_list]
                )
        
        return transcript.fetch()

    except Exception:
        # Fallback: try direct fetch
        fetched = ytt.fetch(video_id)
        return fetched


def segments_to_list(fetched):
    """Convert FetchedTranscript object or list to plain list of dicts."""
    result = []
    for item in fetched:
        # New API returns objects with .text, .start, .duration attributes
        if hasattr(item, 'text'):
            result.append({
                "text": item.text,
                "start": item.start,
                "duration": getattr(item, 'duration', 0)
            })
        else:
            # Already a dict (older API)
            result.append(item)
    return result


def main():
    os.makedirs(RAW_DIR, exist_ok=True)
    config = load_config()

    video_ids, titles = get_playlist_video_ids(config["playlist_url"])

    chapter_order = config.get("chapter_order", [])
    if chapter_order:
        ordered = [v for v in chapter_order if v in video_ids]
        remaining = [v for v in video_ids if v not in ordered]
        video_ids = ordered + remaining
        print(f"Using manual chapter order for {len(ordered)} videos")

    with open("data/video_ids.json", "w") as f:
        json.dump(video_ids, f, indent=2)

    with open("data/video_titles.json", "w") as f:
        json.dump(titles, f, indent=2)

    fetched_count = skipped = failed = 0

    for i, video_id in enumerate(video_ids):
        out_path = os.path.join(RAW_DIR, f"{video_id}.json")

        if os.path.exists(out_path):
            print(f"[{i+1:02d}/{len(video_ids)}] {video_id} — skip (exists)")
            skipped += 1
            continue

        title = titles.get(video_id, "?")
        print(f"[{i+1:02d}/{len(video_ids)}] {video_id} — {title[:60]}")

        try:
            raw = fetch_transcript(video_id)
            segments = segments_to_list(raw)

            output = {
                "video_id": video_id,
                "title": title,
                "playlist_index": i,
                "segment_count": len(segments),
                "transcript": segments,
                "fetched_at": datetime.utcnow().isoformat()
            }
            with open(out_path, "w") as f:
                json.dump(output, f, indent=2)
            print(f"  -> {len(segments)} segments")
            fetched_count += 1

        except (TranscriptsDisabled, NoTranscriptFound) as e:
            log_failure(video_id, "fetch", f"No transcript available: {e}")
            failed += 1
        except Exception as e:
            log_failure(video_id, "fetch", e)
            failed += 1

    print(f"\nStage 1 done. Fetched={fetched_count} Skipped={skipped} Failed={failed}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
