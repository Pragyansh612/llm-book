#!/usr/bin/env python3
"""Stage 4 (Zone 1): Extract structured data from chunks using Gemini."""

import json
import os
import re
from datetime import datetime

from google import genai
from google.genai import types
import jsonschema
from dotenv import load_dotenv

from utils import load_config, load_video_ids, load_chunks_for_video, log_failure, with_retry

load_dotenv()

STRUCTURED_DIR = "data/structured"
SCHEMA_PATH = "schemas/extraction_schema.json"
BATCH_SIZE = 10  # max chunks per API call to avoid output truncation

EXTRACTION_SYSTEM_PROMPT = """You are a technical content extractor. Extract structured information from transcript chunks about building Large Language Models from scratch.

RULES:
1. Only extract information explicitly stated in the chunks.
2. Do NOT infer or add background knowledge.
3. Output JSON only — no markdown fences, no prose.
4. Every item MUST have source_chunks listing exact chunk IDs.
5. For code: set "complete": false if code is cut off.
6. For definitions: only extract terms the speaker explicitly defines.
7. In code strings, escape all backslashes as \\\\ and all quotes as \\".

OUTPUT — return only this exact JSON structure:
{
  "definitions": {
    "<term>": {"text": "<definition>", "source_chunks": ["<id>"]}
  },
  "concepts": [
    {"name": "<name>", "description": "<desc>", "source_chunks": ["<id>"]}
  ],
  "code_snippets": [
    {"code": "<code>", "language": "python", "complete": true, "description": "<desc>", "source_chunks": ["<id>"]}
  ],
  "key_points": [
    {"point": "<point>", "source_chunks": ["<id>"]}
  ]
}"""


def build_prompt(video_id, chunks):
    chunks_text = ""
    for chunk in chunks:
        chunks_text += f"\n--- CHUNK {chunk['chunk_id']} [{chunk['start_timestamp']}–{chunk['end_timestamp']}] ---\n"
        chunks_text += chunk["text"] + "\n"
    return f"Extract from these chunks for video {video_id}. Return only JSON, no fences.\n{chunks_text}"


def clean_json_string(raw):
    """Attempt to fix common JSON issues from LLM output."""
    raw = raw.strip()

    # Strip markdown fences
    if raw.startswith("```"):
        lines = raw.split("\n")
        raw = "\n".join(lines[1:])
        if raw.rstrip().endswith("```"):
            raw = raw.rstrip()[:-3].rstrip()

    # Fix invalid escape sequences like \_ \: \, etc. (not valid JSON escapes)
    # Valid JSON escapes: \" \\ \/ \b \f \n \r \t \uXXXX
    def fix_escapes(m):
        s = m.group(0)
        # Keep valid escapes
        if s in ('\\"', '\\\\', '\\/', '\\b', '\\f', '\\n', '\\r', '\\t'):
            return s
        if re.match(r'\\u[0-9a-fA-F]{4}', s):
            return s
        # Remove invalid backslash (just keep the char)
        return s[1:]

    raw = re.sub(r'\\(.)', fix_escapes, raw)

    # Truncation repair: if JSON is cut off, try to close it
    # Count open braces/brackets
    try:
        json.loads(raw)
        return raw
    except json.JSONDecodeError:
        pass

    # Try truncation repair by finding last complete field
    # Trim to last complete top-level array/object entry
    for trim_pos in range(len(raw) - 1, max(len(raw) - 500, 0), -1):
        candidate = raw[:trim_pos]
        # Try closing open structures
        opens = candidate.count('{') - candidate.count('}')
        aopens = candidate.count('[') - candidate.count(']')
        closing = '}' * max(opens, 0) + ']' * max(aopens, 0)
        try:
            json.loads(candidate + closing)
            return candidate + closing
        except Exception:
            continue

    return raw


def merge_extractions(batches):
    """Merge multiple batch extractions into one."""
    merged = {
        "definitions": {},
        "concepts": [],
        "code_snippets": [],
        "key_points": []
    }
    for batch in batches:
        if not batch:
            continue
        # definitions: dict
        defs = batch.get("definitions", {})
        if isinstance(defs, dict):
            merged["definitions"].update(defs)
        # lists
        for key in ["concepts", "code_snippets", "key_points"]:
            val = batch.get(key, [])
            if isinstance(val, list):
                merged[key].extend(val)

    # Deduplicate key_points by text
    seen_kp = set()
    unique_kp = []
    for kp in merged["key_points"]:
        txt = kp.get("point", "")
        if txt not in seen_kp:
            seen_kp.add(txt)
            unique_kp.append(kp)
    merged["key_points"] = unique_kp

    return merged


def call_batch(client, config, video_id, chunks):
    prompt = build_prompt(video_id, chunks)

    def do_call():
        response = client.models.generate_content(
            model=config["api_model"],
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=EXTRACTION_SYSTEM_PROMPT,
                temperature=config["temperature"],
                max_output_tokens=config["max_tokens"]
            )
        )
        return response.text

    raw = with_retry(do_call, config["retry_attempts"], config["retry_backoff_base"])
    cleaned = clean_json_string(raw)
    return json.loads(cleaned)


def normalize_schema(data, video_id):
    """Ensure data matches expected schema types."""
    # definitions must be dict, not list
    if isinstance(data.get("definitions"), list):
        new_defs = {}
        for item in data["definitions"]:
            if isinstance(item, dict) and "name" in item:
                new_defs[item["name"]] = {
                    "text": item.get("text", item.get("description", "")),
                    "source_chunks": item.get("source_chunks", [])
                }
            elif isinstance(item, str):
                new_defs[item] = {"text": "", "source_chunks": []}
        data["definitions"] = new_defs

    # Ensure all list fields are actually lists
    for key in ["concepts", "code_snippets", "key_points"]:
        if not isinstance(data.get(key), list):
            data[key] = []

    data["video_id"] = video_id
    return data


def main():
    os.makedirs(STRUCTURED_DIR, exist_ok=True)
    config = load_config()

    with open(SCHEMA_PATH) as f:
        schema = json.load(f)

    api_key = os.getenv("GEMINI_API_KEY")
    if not api_key:
        raise EnvironmentError("GEMINI_API_KEY not set in .env")

    client = genai.Client(api_key=api_key)
    video_ids = load_video_ids()
    processed = skipped = failed = 0

    for i, video_id in enumerate(video_ids):
        out_path = os.path.join(STRUCTURED_DIR, f"{video_id}.json")

        if os.path.exists(out_path):
            try:
                with open(out_path) as f:
                    existing = json.load(f)
                jsonschema.validate(instance=existing, schema=schema)
                print(f"[{i+1:02d}] {video_id} — skip (valid)")
                skipped += 1
                continue
            except Exception:
                print(f"[{i+1:02d}] {video_id} — invalid, re-extracting")
                os.remove(out_path)

        chunks = load_chunks_for_video(video_id)
        if not chunks:
            print(f"[{i+1:02d}] {video_id} — no chunks, skip")
            continue

        # Split into batches
        batches_chunks = [chunks[j:j+BATCH_SIZE] for j in range(0, len(chunks), BATCH_SIZE)]
        n_batches = len(batches_chunks)
        print(f"[{i+1:02d}] {video_id} — {len(chunks)} chunks → {n_batches} batch(es)")

        try:
            batch_results = []
            for b_idx, batch in enumerate(batches_chunks):
                print(f"  batch {b_idx+1}/{n_batches} ({len(batch)} chunks)...", end=" ", flush=True)
                result = call_batch(client, config, video_id, batch)
                result = normalize_schema(result, video_id)
                batch_results.append(result)
                print(f"defs={len(result.get('definitions',{}))} concepts={len(result.get('concepts',[]))} code={len(result.get('code_snippets',[]))} kp={len(result.get('key_points',[]))}")

            # Merge all batches
            data = merge_extractions(batch_results)
            data = normalize_schema(data, video_id)

            jsonschema.validate(instance=data, schema=schema)

            data["extracted_at"] = datetime.now().isoformat()
            data["model_used"] = config["api_model"]
            data["chunk_count"] = len(chunks)

            with open(out_path, "w") as f:
                json.dump(data, f, indent=2)

            defs = len(data.get("definitions", {}))
            concepts = len(data.get("concepts", []))
            code = len(data.get("code_snippets", []))
            kp = len(data.get("key_points", []))
            incomplete = sum(1 for c in data.get("code_snippets", []) if not c.get("complete"))
            print(f"  TOTAL -> defs={defs} concepts={concepts} code={code} (incomplete={incomplete}) key_points={kp}")
            processed += 1

        except json.JSONDecodeError as e:
            log_failure(video_id, "extract_parse", f"JSON decode error: {e}")
            failed += 1
        except jsonschema.ValidationError as e:
            log_failure(video_id, "extract_validate", f"Schema: {e.message}")
            failed += 1
        except Exception as e:
            log_failure(video_id, "extract", e)
            failed += 1

    print(f"\nStage 4 done. Processed={processed} Skipped={skipped} Failed={failed}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
