#!/usr/bin/env python3
"""Stage 7: verify sentence-level grounding against cited chunks."""

import json
import os
import re
from datetime import datetime, timezone

from utils import load_all_chunks, load_config

CHAPTERS_DIR = "data/chapters"
OUTPUT_DIR = "output"

STOPWORDS = {
    "the", "a", "an", "and", "or", "to", "of", "in", "for", "on", "with",
    "is", "are", "was", "were", "be", "by", "as", "at", "that", "this",
    "it", "from", "we", "you", "they", "their", "our", "can", "will"
}


def split_substantive_sentences(content):
    sentences = re.split(r'(?<=[.!?])\s+', content)
    return [s.strip() for s in sentences if len(s.strip()) > 20]


def extract_citations(sentence):
    return re.findall(r"\[([a-z0-9_]+)\]", sentence)


def normalize_tokens(text):
    tokens = re.findall(r"[a-zA-Z0-9]+", text.lower())
    return {t for t in tokens if len(t) > 2 and t not in STOPWORDS}


def support_ratio(claim, evidence):
    claim_tokens = normalize_tokens(re.sub(r"\[[a-z0-9_]+\]", "", claim))
    if not claim_tokens:
        return 1.0
    evidence_tokens = normalize_tokens(evidence)
    overlap = len(claim_tokens & evidence_tokens)
    return overlap / len(claim_tokens)


def verify_chapter(chapter, all_chunks, min_ratio):
    violations = []
    sentences = split_substantive_sentences(chapter.get("content", ""))

    for idx, sentence in enumerate(sentences, start=1):
        citations = extract_citations(sentence)
        if not citations:
            violations.append({
                "sentence_index": idx,
                "type": "missing_citation",
                "sentence": sentence
            })
            continue

        valid_citations = [cid for cid in citations if cid in all_chunks]
        if not valid_citations:
            violations.append({
                "sentence_index": idx,
                "type": "invalid_citation",
                "sentence": sentence,
                "citations": citations
            })
            continue

        evidence = " ".join(all_chunks[cid]["text"] for cid in valid_citations)
        ratio = support_ratio(sentence, evidence)
        if ratio < min_ratio:
            violations.append({
                "sentence_index": idx,
                "type": "unsupported_claim",
                "sentence": sentence,
                "citations": valid_citations,
                "support_ratio": round(ratio, 4),
                "min_required": min_ratio
            })

    return {
        "chapter_number": chapter.get("chapter_number"),
        "sentences_checked": len(sentences),
        "violations": violations
    }


def main():
    config = load_config()
    min_ratio = config.get("grounding_min_support_ratio", 0.45)
    os.makedirs(OUTPUT_DIR, exist_ok=True)

    all_chunks = load_all_chunks()
    chapter_files = sorted(
        f for f in os.listdir(CHAPTERS_DIR)
        if f.startswith("chapter_") and f.endswith(".json")
    )

    chapters = []
    for filename in chapter_files:
        with open(os.path.join(CHAPTERS_DIR, filename)) as f:
            chapters.append(json.load(f))

    if not chapters:
        print("No chapters found. Run stage 5 first.")
        return

    chapter_reports = []
    total_violations = 0
    for chapter in chapters:
        report = verify_chapter(chapter, all_chunks, min_ratio)
        chapter_reports.append(report)
        total_violations += len(report["violations"])
        print(
            f"Ch{chapter['chapter_number']:02d}: "
            f"{report['sentences_checked']} sentences, "
            f"{len(report['violations'])} violations"
        )

    summary = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "grounding_min_support_ratio": min_ratio,
        "chapters_checked": len(chapter_reports),
        "total_violations": total_violations,
        "pass": total_violations == 0,
        "chapter_reports": chapter_reports
    }

    out_path = os.path.join(OUTPUT_DIR, "grounding_report.json")
    with open(out_path, "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\nGrounding report saved: {out_path}")
    if total_violations > 0:
        raise SystemExit("Grounding verification failed. Review output/grounding_report.json.")

    print("Grounding verification passed.")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
