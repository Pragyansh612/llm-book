#!/usr/bin/env python3
"""Evaluation layer: citation coverage, chunk utilization, manual sample."""

import json
import os
import random
import re
from datetime import datetime, timezone

from utils import load_config, load_video_ids, load_all_chunks

CHAPTERS_DIR = "data/chapters"
OUTPUT_DIR = "output"


def count_citation_coverage(content):
    """% of substantive sentences that contain at least one chunk citation."""
    sentences = re.split(r'(?<=[.!?])\s+', content)
    substantive = [s for s in sentences if len(s.strip()) > 15]
    cited = [s for s in substantive if re.search(r'\[v\d+_c\d+\]', s)]
    if not substantive:
        return 0.0, 0, 0
    return len(cited) / len(substantive), len(cited), len(substantive)


def compute_chunk_utilization(chapters, all_chunks):
    """% of all chunks that appear in at least one citation."""
    all_cited = set()
    for ch in chapters:
        all_cited.update(ch.get("citations_used", []))
    total = len(all_chunks)
    utilized = len(all_cited & set(all_chunks.keys()))
    return utilized / total if total > 0 else 0.0, utilized, total


def validate_citation_integrity(chapters, all_chunks):
    invalid = []
    for chapter in chapters:
        used = chapter.get("citations_used", [])
        missing = sorted([cid for cid in used if cid not in all_chunks])
        if missing:
            invalid.append({
                "chapter": chapter.get("chapter_number"),
                "invalid_citations": missing
            })
    return invalid


def extract_claims_for_sample(chapters, all_chunks, n=10):
    """Extract random (claim, citation, chunk_text) tuples for manual verification."""
    all_pairs = []
    for chapter in chapters:
        content = chapter.get("content", "")
        sentences = re.split(r'(?<=[.!?])\s+', content)
        for sentence in sentences:
            citations = re.findall(r'\[([a-z0-9_]+)\]', sentence)
            if citations and len(sentence.strip()) > 20:
                # Clean sentence (remove citation markers)
                clean = re.sub(r'\[[a-z0-9_]+\]', '', sentence).strip()
                for cid in citations:
                    if cid in all_chunks:
                        all_pairs.append({
                            "chapter": chapter["chapter_number"],
                            "claim": clean,
                            "citation": cid,
                            "chunk_text": all_chunks[cid]["text"],
                            "video": all_chunks[cid]["video_id"],
                            "timestamp": f"{all_chunks[cid]['start_timestamp']}–{all_chunks[cid]['end_timestamp']}"
                        })

    sample = random.sample(all_pairs, min(n, len(all_pairs)))
    return sample


def main():
    config = load_config()
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_chunks = load_all_chunks()
    video_ids = load_video_ids()
    eval_count = config.get("eval_videos", 3)
    random.seed(config.get("eval_random_seed", 42))

    # Load chapters (optionally only first N for pre-scale eval)
    chapter_files = sorted([
        f for f in os.listdir(CHAPTERS_DIR)
        if f.startswith("chapter_") and f.endswith(".json")
    ])

    chapters = []
    for fname in chapter_files:
        with open(os.path.join(CHAPTERS_DIR, fname)) as f:
            chapters.append(json.load(f))

    if not chapters:
        print("No chapters found. Run stage 5 first.")
        return

    print(f"\nEvaluating {len(chapters)} chapters (full_scale={len(chapters) >= eval_count})\n")
    print("=" * 60)

    # --- Metric 1: Citation Coverage ---
    print("METRIC 1: Citation Coverage (per chapter)")
    coverages = []
    for ch in chapters:
        cov, cited, total = count_citation_coverage(ch.get("content", ""))
        coverages.append(cov)
        status = "OK" if cov >= config["citation_coverage_threshold"] else "BELOW THRESHOLD"
        print(f"  Ch{ch['chapter_number']:02d}: {cov:.1%} ({cited}/{total} sentences cited) [{status}]")

    avg_coverage = sum(coverages) / len(coverages) if coverages else 0
    threshold = config["citation_coverage_threshold"]
    print(f"\n  AVERAGE: {avg_coverage:.1%} (threshold: {threshold:.0%})")
    print(f"  RESULT: {'PASS' if avg_coverage >= threshold else 'FAIL — tighten generation prompt'}")

    # --- Integrity Check: citation IDs must exist in chunks index ---
    print("\nINTEGRITY CHECK: Citation IDs exist in chunk index")
    integrity_issues = validate_citation_integrity(chapters, all_chunks)
    if integrity_issues:
        print(f"  FAIL: {len(integrity_issues)} chapter(s) contain invalid citations")
    else:
        print("  PASS: all citation IDs resolve to known chunks")

    # --- Metric 2: Chunk Utilization ---
    print("\nMETRIC 2: Chunk Utilization")
    util, utilized, total_chunks = compute_chunk_utilization(chapters, all_chunks)
    print(f"  {utilized}/{total_chunks} chunks cited ({util:.1%})")
    print(f"  RESULT: {'OK' if util >= config['chunk_utilization_threshold'] else 'LOW — check over-extraction'}")

    # --- Metric 3: Manual Verification Sample ---
    print(f"\nMETRIC 3: Manual Verification Sample (n={config['manual_sample_size']})")
    sample = extract_claims_for_sample(chapters, all_chunks, config["manual_sample_size"])

    sample_rows = []
    for j, item in enumerate(sample):
        print(f"\n  [{j+1}] Ch{item['chapter']} | {item['citation']} | {item['timestamp']}")
        print(f"      CLAIM: {item['claim'][:100]}")
        print(f"      CHUNK: {item['chunk_text'][:100]}...")
        sample_rows.append({
            "index": j + 1,
            "chapter": item["chapter"],
            "claim": item["claim"],
            "citation": item["citation"],
            "timestamp": item["timestamp"],
            "chunk_text": item["chunk_text"],
            "verdict": "PENDING_MANUAL_REVIEW"
        })

    # Save full report
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "chapters_evaluated": len(chapters),
        "metrics": {
            "citation_coverage": {
                "average": round(avg_coverage, 4),
                "threshold": threshold,
                "pass": avg_coverage >= threshold,
                "per_chapter": {f"ch{ch['chapter_number']:02d}": round(cov, 4)
                                for ch, cov in zip(chapters, coverages)}
            },
            "chunk_utilization": {
                "rate": round(util, 4),
                "utilized": utilized,
                "total": total_chunks,
                "threshold": config["chunk_utilization_threshold"],
                "pass": util >= config["chunk_utilization_threshold"]
            },
            "citation_integrity": {
                "pass": len(integrity_issues) == 0,
                "issues": integrity_issues
            }
        },
        "manual_verification_sample": sample_rows,
        "eval_random_seed": config.get("eval_random_seed", 42)
    }

    report_path = os.path.join(OUTPUT_DIR, "evaluation_report.json")
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nFull report saved: {report_path}")
    print("\nNext step for manual verification:")
    print("  Open output/evaluation_report.json")
    print("  For each item in manual_verification_sample:")
    print("  - Read the CLAIM and CHUNK TEXT")
    print("  - Set verdict to: supported / partially_supported / unsupported")
    print("=" * 60)


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
