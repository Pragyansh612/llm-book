#!/usr/bin/env python3
"""Stage 5 (Zone 2): Generate chapter prose using Gemini."""

import json
import os
import re
import time
from datetime import datetime

from google import genai
from google.genai import types
import jsonschema
from dotenv import load_dotenv

from utils import (load_config, load_video_ids, load_all_chunks,
                   log_failure, with_retry, load_book_state, save_book_state)

load_dotenv()

CHAPTERS_DIR = "data/chapters"
STRUCTURED_DIR = "data/structured"
SCHEMA_PATH = "schemas/chapter_schema.json"

GENERATION_SYSTEM_PROMPT = """You are a technical book author writing a chapter for "Building LLMs from Scratch."

SOURCE MATERIAL:
- You will receive a structured extraction (definitions, concepts, code, key points) from a video.
- You will receive the relevant transcript chunks (with chunk IDs and timestamps).
- You will receive the current book state (terms already defined, concepts already introduced).

WRITING RULES — NON-NEGOTIABLE:
1. EVERY sentence you write must be traceable to at least one extracted item or chunk.
2. Add inline citations using the format [v{n}_c{n}] immediately after each sentence that uses that chunk.
3. Do NOT introduce facts, concepts, or explanations not present in the source material.
4. Do NOT write bridging sentences that assume background knowledge not in the chunks.
5. Do NOT redefine terms already in book_state — reference them instead.
6. For code snippets marked incomplete, add a comment: # [truncated — see source video]
7. Chapter transitions must use this exact template: "In this chapter, we explore [X]. Building on [Y from previous chapter if applicable], we will cover: [bullet list of topics]."

OUTPUT FORMAT — return only valid JSON, no markdown fences:
{
  "chapter_number": <int>,
  "title": "<chapter title>",
  "content": "<full chapter in Markdown with [chunk_id] citations inline>",
  "citations_used": ["<chunk_id>", ...],
  "new_terms_defined": ["<term>", ...]
}"""


def build_generation_prompt(video_id, chapter_number, extraction, chunks, book_state, title):
    chunks_text = ""
    for chunk in chunks:
        chunks_text += f"\n[{chunk['chunk_id']}] ({chunk['start_timestamp']}–{chunk['end_timestamp']}):\n{chunk['text']}\n"

    defined_terms = list(book_state.get("terms_defined", {}).keys())
    introduced_concepts = book_state.get("concepts_introduced", [])

    book_state_summary = f"""Terms already defined (do not redefine): {', '.join(defined_terms[:30]) if defined_terms else 'none'}
Concepts already introduced: {', '.join(introduced_concepts[:20]) if introduced_concepts else 'none'}
Chapters completed: {len(book_state.get('chapters_completed', []))}"""

    return f"""Write Chapter {chapter_number} of "Building LLMs from Scratch."

VIDEO: {video_id}
TITLE: {title}

=== BOOK STATE ===
{book_state_summary}

=== STRUCTURED EXTRACTION ===
{json.dumps(extraction, indent=2)[:6000]}

=== TRANSCRIPT CHUNKS (with IDs for citation) ===
{chunks_text[:8000]}

Write the full chapter now. Every sentence must cite at least one chunk ID. Return only the JSON object, no markdown fences."""


def filter_extraction_for_chunks(extraction, chunk_ids):
    chunk_ids = set(chunk_ids)
    filtered = {"definitions": {}, "concepts": [], "code_snippets": [], "key_points": []}

    for term, item in extraction.get("definitions", {}).items():
        if chunk_ids.intersection(item.get("source_chunks", [])):
            filtered["definitions"][term] = item

    for key in ["concepts", "code_snippets", "key_points"]:
        for item in extraction.get(key, []):
            if chunk_ids.intersection(item.get("source_chunks", [])):
                filtered[key].append(item)
    return filtered


def chunk_batches(chunks, batch_size):
    if batch_size <= 0:
        return [chunks]
    return [chunks[i:i + batch_size] for i in range(0, len(chunks), batch_size)]


def strip_fences(raw):
    raw = raw.strip()
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:])
        if raw.rstrip().endswith("```"):
            raw = raw.rstrip()[:-3].rstrip()
    return raw


def call_generation_api(client, config, prompt):
    def do_call():
        response = client.models.generate_content(
            model=config["api_model"],
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=GENERATION_SYSTEM_PROMPT,
                temperature=config["temperature"],
                max_output_tokens=config["max_tokens"]
            )
        )
        return response.text

    raw = with_retry(do_call, config["retry_attempts"], config["retry_backoff_base"])
    time.sleep(4)  # stay under RPM limit
    return json.loads(strip_fences(raw))


def generate_chapter_with_batches(client, config, video_id, chapter_number, extraction, chunks, book_state, title):
    max_prompt_chunks = config.get("max_prompt_chunks_per_call", 12)
    batches = chunk_batches(chunks, max_prompt_chunks)

    contents = []
    citations_used = []
    new_terms_defined = []
    chapter_title = title

    for idx, batch in enumerate(batches, start=1):
        chunk_ids = [c["chunk_id"] for c in batch]
        extraction_subset = filter_extraction_for_chunks(extraction, chunk_ids)
        section_prompt = build_generation_prompt(
            video_id=video_id,
            chapter_number=chapter_number,
            extraction=extraction_subset,
            chunks=batch,
            book_state=book_state,
            title=f"{title} (section {idx}/{len(batches)})"
        )
        section_data = call_generation_api(client, config, section_prompt)

        if section_data.get("title") and idx == 1:
            chapter_title = section_data["title"]
        content = section_data.get("content", "").strip()
        if content:
            contents.append(content)

        citations_used.extend(section_data.get("citations_used", []))
        new_terms_defined.extend(section_data.get("new_terms_defined", []))

    return {
        "chapter_number": chapter_number,
        "title": chapter_title,
        "content": "\n\n".join(contents).strip(),
        "citations_used": sorted(set(citations_used)),
        "new_terms_defined": sorted(set(new_terms_defined))
    }


def update_book_state(state, chapter_data, extraction, chapter_number, video_id, source_chunk):
    for term in chapter_data.get("new_terms_defined", []):
        if term not in state["terms_defined"]:
            definition_text = ""
            if term in extraction.get("definitions", {}):
                definition_text = extraction["definitions"][term]["text"]
            state["terms_defined"][term] = {
                "definition": definition_text,
                "source_chunk": source_chunk,
                "introduced_in_chapter": chapter_number
            }
    for concept in extraction.get("concepts", []):
        name = concept["name"]
        if name not in state["concepts_introduced"]:
            state["concepts_introduced"].append(name)
    state["chapters_completed"].append({
        "chapter_number": chapter_number,
        "video_id": video_id,
        "title": chapter_data.get("title", ""),
        "completed_at": datetime.now().isoformat()
    })
    return state


def extract_citation_count(content):
    sentences = [s for s in re.split(r'(?<=[.!?])\s+', content) if len(s.strip()) > 10]
    cited = sum(1 for s in sentences if re.search(r'\[v\d+_c\d+\]', s))
    total = len(sentences)
    return cited, total


def find_uncited_sentences(content):
    sentences = [s.strip() for s in re.split(r'(?<=[.!?])\s+', content) if len(s.strip()) > 20]
    return [s for s in sentences if not re.search(r'\[v\d+_c\d+\]', s)]


def chapter_meets_quality_gate(chapter_data, all_chunks, min_coverage):
    content = chapter_data.get("content", "")
    cited, total = extract_citation_count(content)
    coverage = cited / total if total > 0 else 0
    if coverage < min_coverage or coverage > 1:
        return False, f"coverage={coverage:.3f}"

    uncited = find_uncited_sentences(content)
    if uncited:
        return False, f"uncited_sentences={len(uncited)}"

    known_chunk_ids = set(all_chunks.keys())
    unknown_citations = [
        cid for cid in chapter_data.get("citations_used", [])
        if cid not in known_chunk_ids
    ]
    if unknown_citations:
        return False, f"invalid_citations={len(unknown_citations)}"
    return True, "ok"


def repair_json(raw):
    """Try to fix truncated JSON from generation."""
    raw = raw.strip()
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        pass
    # Try closing open structures
    opens = raw.count('{') - raw.count('}')
    aopens = raw.count('[') - raw.count(']')
    # Find last complete string value to trim to
    for trim in range(len(raw)-1, max(len(raw)-200, 0), -1):
        candidate = raw[:trim]
        closing = '}' * max(raw[:trim].count('{') - raw[:trim].count('}'), 0)
        try:
            return json.loads(candidate + '"' + closing if not candidate.rstrip().endswith('"') else candidate + closing)
        except Exception:
            try:
                return json.loads(candidate + closing)
            except Exception:
                continue
    raise json.JSONDecodeError("Could not repair JSON", raw, 0)


def main():
    os.makedirs(CHAPTERS_DIR, exist_ok=True)
    config = load_config()

    with open(SCHEMA_PATH) as f:
        schema = json.load(f)

    with open("data/video_titles.json") as f:
        video_titles = json.load(f)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set in .env")

    client = genai.Client(api_key=api_key)
    video_ids = load_video_ids()
    all_chunks = load_all_chunks()
    min_coverage = config.get("citation_coverage_threshold", 0.85)
    processed = skipped = failed = 0

    for chapter_number, video_id in enumerate(video_ids, start=1):
        out_path = os.path.join(CHAPTERS_DIR, f"chapter_{chapter_number:02d}.json")

        if os.path.exists(out_path):
            try:
                with open(out_path) as f:
                    existing = json.load(f)
                jsonschema.validate(instance=existing, schema=schema)
                ok, reason = chapter_meets_quality_gate(existing, all_chunks, min_coverage)
                if ok:
                    print(f"[Ch{chapter_number:02d}] {video_id} — skip (valid + quality gate)")
                    skipped += 1
                    continue
                print(f"[Ch{chapter_number:02d}] {video_id} — quality gate failed ({reason}), regenerating")
            except Exception:
                print(f"[Ch{chapter_number:02d}] {video_id} — invalid, regenerating")
            os.remove(out_path)

        extraction_path = os.path.join(STRUCTURED_DIR, f"{video_id}.json")
        if not os.path.exists(extraction_path):
            print(f"[Ch{chapter_number:02d}] {video_id} — no extraction, skip")
            continue

        with open(extraction_path) as f:
            extraction = json.load(f)

        chunks = [c for c in all_chunks.values() if c["video_id"] == video_id]
        chunks.sort(key=lambda x: x["chunk_index"])

        title = video_titles.get(video_id, f"Chapter {chapter_number}")
        book_state = load_book_state()
        source_chunk = chunks[0]["chunk_id"] if chunks else f"v{chapter_number:02d}_c001"

        print(f"[Ch{chapter_number:02d}] {video_id} — {title[:55]}...")

        try:
            chapter_data = generate_chapter_with_batches(
                client=client,
                config=config,
                video_id=video_id,
                chapter_number=chapter_number,
                extraction=extraction,
                chunks=chunks,
                book_state=book_state,
                title=title
            )

            # Ensure required fields exist
            if "citations_used" not in chapter_data:
                citations = re.findall(r'\[([a-z0-9_]+)\]', chapter_data.get("content", ""))
                chapter_data["citations_used"] = list(set(citations))
            if "new_terms_defined" not in chapter_data:
                chapter_data["new_terms_defined"] = []

            jsonschema.validate(instance=chapter_data, schema=schema)

            cited, total_sentences = extract_citation_count(chapter_data["content"])
            coverage = cited / total_sentences if total_sentences > 0 else 0
            if coverage > 1:
                raise ValueError(f"Invalid citation coverage (>1): {coverage}")
            uncited = find_uncited_sentences(chapter_data["content"])
            if uncited:
                raise ValueError(f"Chapter contains {len(uncited)} uncited substantive sentences")

            known_chunk_ids = set(all_chunks.keys())
            unknown_citations = sorted(
                cid for cid in chapter_data.get("citations_used", [])
                if cid not in known_chunk_ids
            )
            if unknown_citations:
                raise ValueError(
                    f"Chapter has invalid citation IDs: {unknown_citations[:5]}"
                )

            chapter_data["_meta"] = {
                "video_id": video_id,
                "citation_coverage": round(coverage, 4),
                "cited_sentences": cited,
                "total_sentences": total_sentences,
                "generated_at": datetime.now().isoformat(),
                "model_used": config["api_model"]
            }

            with open(out_path, "w") as f:
                json.dump(chapter_data, f, indent=2)

            book_state = update_book_state(
                book_state, chapter_data, extraction, chapter_number, video_id, source_chunk
            )
            save_book_state(book_state, chapter_number=chapter_number)

            print(f"  -> {len(chapter_data['content'])} chars | "
                  f"coverage={coverage:.0%} | "
                  f"terms={len(chapter_data.get('new_terms_defined', []))}")
            processed += 1

        except json.JSONDecodeError as e:
            log_failure(video_id, "generate_parse", f"JSON: {e}")
            failed += 1
        except jsonschema.ValidationError as e:
            log_failure(video_id, "generate_validate", f"Schema: {e.message}")
            failed += 1
        except Exception as e:
            log_failure(video_id, "generate", e)
            failed += 1

    print(f"\nStage 5 done. Processed={processed} Skipped={skipped} Failed={failed}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
