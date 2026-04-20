#!/usr/bin/env python3
"""Stage 6 (Zone 3): Assemble chapters, resolve citations, render PDF."""

import json
import os
import re
import subprocess
import hashlib
from datetime import datetime

from utils import load_all_chunks, load_video_ids, format_timestamp

CHAPTERS_DIR = "data/chapters"
OUTPUT_DIR = "output"
TEMPLATES_DIR = "templates"


def resolve_citations(content, all_chunks):
    def replace_match(m):
        chunk_id = m.group(1)
        if chunk_id in all_chunks:
            chunk = all_chunks[chunk_id]
            video_num = chunk["playlist_index"] + 1
            return f"[Video {video_num}, {chunk['start_timestamp']}–{chunk['end_timestamp']}]"
        return m.group(0)
    return re.sub(r'\[([a-z0-9_]+)\]', replace_match, content)


def load_chapters():
    chapters = []
    files = sorted([f for f in os.listdir(CHAPTERS_DIR) if f.startswith("chapter_") and f.endswith(".json")])
    for filename in files:
        with open(os.path.join(CHAPTERS_DIR, filename)) as f:
            chapters.append(json.load(f))
    chapters.sort(key=lambda x: x["chapter_number"])
    return chapters


def build_transition(chapter, previous_chapter):
    if previous_chapter is None:
        return ""
    prev_title = previous_chapter.get("title", f"Chapter {chapter['chapter_number'] - 1}")
    return f"\n\n> *[Editorial: Continuing from \"{prev_title}\"]*\n\n"


def chapter_to_markdown(chapter, all_chunks, previous_chapter=None):
    num = chapter["chapter_number"]
    title = chapter.get("title", f"Chapter {num}")
    content = chapter.get("content", "")
    resolved = resolve_citations(content, all_chunks)
    transition = build_transition(chapter, previous_chapter)
    md = f"# Chapter {num}: {title}\n"
    md += transition
    md += resolved
    return md


def build_preface(chapters, video_titles):
    preface = """# Preface

> *[Editorial Note: This book was generated from the YouTube playlist "Building LLMs from Scratch" using an automated pipeline. All technical content is sourced directly from video transcripts. Citations reference the originating video and timestamp. Transitions are editorial and labeled as such.]*

## Contents

"""
    for chapter in chapters:
        num = chapter["chapter_number"]
        title = chapter.get("title", f"Chapter {num}")
        preface += f"- **Chapter {num}**: {title}\n"
    preface += f"\n---\n\n*Generated: {datetime.now().strftime('%Y-%m-%d')}*\n\n"
    return preface


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8192), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    all_chunks = load_all_chunks()
    chapters = load_chapters()

    if not chapters:
        print("No chapters found.")
        return

    with open("data/video_titles.json") as f:
        video_titles = json.load(f)

    print(f"Assembling {len(chapters)} chapters...")

    manuscript_parts = [build_preface(chapters, video_titles)]
    previous_chapter = None
    for chapter in chapters:
        md = chapter_to_markdown(chapter, all_chunks, previous_chapter)
        manuscript_parts.append(md)
        previous_chapter = chapter

    manuscript = "\n\n---\n\n".join(manuscript_parts)

    manuscript_path = os.path.join(OUTPUT_DIR, "manuscript.md")
    with open(manuscript_path, "w") as f:
        f.write(manuscript)
    print(f"Wrote {manuscript_path} ({len(manuscript)} chars)")

    # Citation index
    cited_chunks = set()
    for chapter in chapters:
        for cid in chapter.get("citations_used", []):
            cited_chunks.add(cid)

    appendix = "\n\n---\n\n# Appendix: Citation Index\n\n"
    appendix += "| Citation | Video | Timestamp | Preview |\n"
    appendix += "|----------|-------|-----------|--------|\n"
    for cid in sorted(cited_chunks):
        if cid in all_chunks:
            chunk = all_chunks[cid]
            preview = chunk["text"][:80].replace("|", "-") + "..."
            appendix += f"| {cid} | Video {chunk['playlist_index']+1} | {chunk['start_timestamp']}–{chunk['end_timestamp']} | {preview} |\n"

    with open(os.path.join(OUTPUT_DIR, "citation_index.md"), "w") as f:
        f.write(appendix)

    meta = {
        "chapters": len(chapters),
        "total_citations": len(cited_chunks),
        "total_chunks": len(all_chunks),
        "built_at": datetime.now().isoformat()
    }
    with open(os.path.join(OUTPUT_DIR, "build_meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    # Render PDF — no custom template, pandoc handles \tightlist itself
    pdf_path = os.path.join(OUTPUT_DIR, "book.pdf")
    print("Rendering PDF with pandoc...")
    pandoc_cmd = [
        "pandoc",
        manuscript_path,
        "-o", pdf_path,
        "--pdf-engine=xelatex",
        "--toc",
        "--toc-depth=2",
        "-V", "geometry:margin=1in",
        "-V", "fontsize=12pt",
        "-V", "mainfont=DejaVu Serif",
        "-V", "monofont=DejaVu Sans Mono",
        "--highlight-style=tango",
        "--variable", "colorlinks=true"
    ]

    result = subprocess.run(pandoc_cmd, capture_output=True, text=True)
    if result.returncode == 0:
        size_kb = os.path.getsize(pdf_path) // 1024
        print(f"PDF rendered: {pdf_path} ({size_kb} KB)")
    else:
        print(f"Pandoc error: {result.stderr[:500]}")
        # Fallback: try with pdflatex
        print("Trying pdflatex fallback...")
        pandoc_cmd[pandoc_cmd.index("xelatex")] = "pdflatex"
        result2 = subprocess.run(pandoc_cmd[:-2] + pandoc_cmd[-2:], capture_output=True, text=True)
        if result2.returncode == 0:
            size_kb = os.path.getsize(pdf_path) // 1024
            print(f"PDF rendered (pdflatex): {pdf_path} ({size_kb} KB)")
        else:
            print(f"pdflatex also failed: {result2.stderr[:300]}")
            print("Manuscript is at output/manuscript.md — convert manually if needed.")

    # Build run manifest for reproducibility/auditing
    commit = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True, text=True
    )
    config_hash = sha256_file("config.yaml") if os.path.exists("config.yaml") else None
    manifest = {
        "generated_at": datetime.utcnow().isoformat(),
        "git_commit": commit.stdout.strip() if commit.returncode == 0 else None,
        "config_sha256": config_hash,
        "artifacts": {}
    }
    for filename in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, filename)
        if os.path.isfile(path):
            manifest["artifacts"][filename] = {
                "size_bytes": os.path.getsize(path),
                "sha256": sha256_file(path)
            }
    with open(os.path.join(OUTPUT_DIR, "run_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nDone. Chapters={len(chapters)} Citations={len(cited_chunks)}")
    print(f"Output files:")
    for f in os.listdir(OUTPUT_DIR):
        path = os.path.join(OUTPUT_DIR, f)
        print(f"  {path} ({os.path.getsize(path)//1024} KB)")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
