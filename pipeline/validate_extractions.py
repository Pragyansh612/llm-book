#!/usr/bin/env python3
"""Pre-generation validation: inspect extraction quality before chapter generation."""

import json
import os

from utils import load_video_ids, load_all_chunks

STRUCTURED_DIR = "data/structured"


def validate_all():
    video_ids = load_video_ids()
    all_chunks = load_all_chunks()

    print("=" * 70)
    print("EXTRACTION VALIDATION REPORT")
    print("=" * 70)

    total_defs = total_concepts = total_code = total_kp = 0
    total_incomplete = 0
    issues = []

    for i, video_id in enumerate(video_ids):
        path = os.path.join(STRUCTURED_DIR, f"{video_id}.json")
        if not os.path.exists(path):
            print(f"  [MISSING] {video_id} — no extraction file")
            issues.append(f"{video_id}: no extraction file")
            continue

        with open(path) as f:
            data = json.load(f)

        defs = data.get("definitions", {})
        concepts = data.get("concepts", [])
        code = data.get("code_snippets", [])
        kp = data.get("key_points", [])
        incomplete = [c for c in code if not c.get("complete", True)]

        # Chunk utilization for this video
        video_chunks = {cid for cid, ch in all_chunks.items() if ch["video_id"] == video_id}
        cited_chunks = set()
        for item_list in [list(defs.values()), concepts, code, kp]:
            for item in item_list:
                for cid in item.get("source_chunks", []):
                    cited_chunks.add(cid)

        utilization = len(cited_chunks & video_chunks) / len(video_chunks) if video_chunks else 0

        # Check for items with no source_chunks (grounding violations)
        ungrounded = 0
        for d in defs.values():
            if not d.get("source_chunks"):
                ungrounded += 1
        for item in concepts + code + kp:
            if not item.get("source_chunks"):
                ungrounded += 1

        status = "OK" if ungrounded == 0 else f"WARN({ungrounded} ungrounded)"

        print(f"[v{i+1:02d}] {video_id}")
        print(f"       defs={len(defs):3d}  concepts={len(concepts):3d}  "
              f"code={len(code):3d}(incomplete={len(incomplete)})  "
              f"key_points={len(kp):3d}")
        print(f"       chunk_utilization={utilization:.1%}  status={status}")

        if ungrounded > 0:
            issues.append(f"{video_id}: {ungrounded} items with no source_chunks")

        total_defs += len(defs)
        total_concepts += len(concepts)
        total_code += len(code)
        total_kp += len(kp)
        total_incomplete += len(incomplete)

    print()
    print("=" * 70)
    print("TOTALS")
    print(f"  Definitions:  {total_defs}")
    print(f"  Concepts:     {total_concepts}")
    print(f"  Code snippets:{total_code} ({total_incomplete} incomplete)")
    print(f"  Key points:   {total_kp}")
    print()

    if issues:
        print("ISSUES FOUND:")
        for issue in issues:
            print(f"  !! {issue}")
        print()
        print("Fix these before running stage 5 (chapter generation).")
    else:
        print("No issues found. Ready for chapter generation.")

    print("=" * 70)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    validate_all()
