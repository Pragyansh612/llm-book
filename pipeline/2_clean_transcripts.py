#!/usr/bin/env python3
"""Stage 2: Clean transcripts — deterministic ASR correction only. No LLM."""

import json
import os
import re
from datetime import datetime

from utils import load_config, log_failure

RAW_DIR = "data/raw_transcripts"
CLEAN_DIR = "data/clean_transcripts"
CORRECTIONS_LOG = "logs/corrections.jsonl"

# Curated ML/LLM terminology corrections
# key = what ASR produces (lowercase for matching), value = correct form
ML_CORRECTIONS = {
    # Softmax
    "soft max": "softmax",
    "soft macs": "softmax",
    "softmax's": "softmax",
    # PyTorch
    "pie torch": "PyTorch",
    "pi torch": "PyTorch",
    "pytorch": "PyTorch",
    "pie torched": "PyTorch",
    # TensorFlow
    "tensor flow": "TensorFlow",
    "tensorflow": "TensorFlow",
    # Attention
    "a tension head": "attention head",
    "attention had": "attention head",
    "a tension": "attention",
    "self a tension": "self-attention",
    "self attention": "self-attention",
    "multi head attention": "multi-head attention",
    "multi-head attention": "multi-head attention",
    "multi headed attention": "multi-headed attention",
    # Backprop
    "back prop": "backprop",
    "back propagation": "backpropagation",
    "back propagate": "backpropagate",
    # Gradient
    "gradient decent": "gradient descent",
    "gradient dissent": "gradient descent",
    # Embeddings
    "embed dings": "embeddings",
    "embed ing": "embedding",
    "embedded ding": "embedding",
    # Tokenization
    "token izer": "tokenizer",
    "token eyes": "tokenize",
    "token ization": "tokenization",
    "byte pair encoding": "byte pair encoding",
    # Normalization
    "layer norm": "LayerNorm",
    "batch norm": "BatchNorm",
    "layer normalization": "layer normalization",
    # Activations
    "relu": "ReLU",
    "re lu": "ReLU",
    "gelu": "GELU",
    "ge lu": "GELU",
    # Optimizers
    "adam w": "AdamW",
    "adamw": "AdamW",
    # Libraries
    "numpy": "NumPy",
    "num pi": "NumPy",
    "num pie": "NumPy",
    "hugging face": "Hugging Face",
    "huggingface": "Hugging Face",
    # Architectures
    "feed forward": "feedforward",
    "feedforward": "feedforward",
    "positional encoding": "positional encoding",
    "encoder decoder": "encoder-decoder",
    "cross entropy": "cross-entropy",
    "cross-entropy": "cross-entropy",
    # Terms
    "hyper parameter": "hyperparameter",
    "hyper parameters": "hyperparameters",
    "fine tune": "fine-tune",
    "fine tuning": "fine-tuning",
    "fine tuned": "fine-tuned",
    "pre train": "pre-train",
    "pre training": "pre-training",
    "pre trained": "pre-trained",
    "log its": "logits",
    "log it": "logit",
    "context window": "context window",
    "weight decay": "weight decay",
    "learning rate": "learning rate",
    "k nearest": "k-nearest",
    "dot product": "dot product",
    # Acronyms (lowercase -> correct case)
    r"\bllm\b": "LLM",
    r"\bllms\b": "LLMs",
    r"\bgpt\b": "GPT",
    r"\bbert\b": "BERT",
    r"\bcuda\b": "CUDA",
    r"\bgpu\b": "GPU",
    r"\bcpu\b": "CPU",
    r"\bapi\b": "API",
    r"\bmlp\b": "MLP",
    r"\bffn\b": "FFN",
}


def apply_corrections(text, video_id, corrections_accumulator):
    """Apply corrections to a single text segment."""
    original = text

    for wrong, right in ML_CORRECTIONS.items():
        if wrong.startswith(r"\b"):
            # Regex pattern
            pattern = wrong
            new_text = re.sub(pattern, right, text, flags=re.IGNORECASE)
        else:
            # Simple case-insensitive word/phrase replacement
            pattern = r"(?<![a-zA-Z])" + re.escape(wrong) + r"(?![a-zA-Z])"
            new_text = re.sub(pattern, right, text, flags=re.IGNORECASE)

        if new_text != text:
            key = f"{wrong}|||{right}"
            if key not in corrections_accumulator:
                corrections_accumulator[key] = {
                    "original": wrong,
                    "corrected": right,
                    "video": video_id,
                    "count": 0
                }
            corrections_accumulator[key]["count"] += new_text.count(right) - text.count(right)
            text = new_text

    # General cleanup
    text = re.sub(r'\s+', ' ', text).strip()
    text = re.sub(r'\[Music\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[Applause\]', '', text, flags=re.IGNORECASE)
    text = re.sub(r'\[.*?\]', '', text)  # Remove any [bracketed] ASR artifacts
    text = text.strip()

    return text


def compute_correction_rate(original_segments, cleaned_segments):
    total_tokens = 0
    corrected_tokens = 0
    for orig, clean in zip(original_segments, cleaned_segments):
        orig_words = orig["text"].split()
        clean_words = clean["text"].split()
        total_tokens += len(orig_words)
        corrected_tokens += sum(1 for o, c in zip(orig_words, clean_words) if o != c)
    if total_tokens == 0:
        return 0.0
    return corrected_tokens / total_tokens


def main():
    os.makedirs(CLEAN_DIR, exist_ok=True)

    raw_files = [f for f in os.listdir(RAW_DIR) if f.endswith(".json")]
    print(f"Found {len(raw_files)} raw transcripts to clean")

    total_cleaned = total_skipped = total_failed = 0

    for filename in raw_files:
        video_id = filename.replace(".json", "")
        out_path = os.path.join(CLEAN_DIR, f"{video_id}.json")

        if os.path.exists(out_path):
            print(f"{video_id} — skip (exists)")
            total_skipped += 1
            continue

        raw_path = os.path.join(RAW_DIR, filename)
        try:
            with open(raw_path) as f:
                data = json.load(f)

            segments = data["transcript"]
            corrections_accumulator = {}

            cleaned_segments = []
            for seg in segments:
                cleaned_text = apply_corrections(seg["text"], video_id, corrections_accumulator)
                cleaned_segments.append({
                    "text": cleaned_text,
                    "start": seg["start"],
                    "duration": seg.get("duration", 0)
                })

            correction_rate = compute_correction_rate(segments, cleaned_segments)
            total_tokens = sum(len(s["text"].split()) for s in segments)

            output = {
                "video_id": video_id,
                "title": data.get("title", ""),
                "playlist_index": data.get("playlist_index", 0),
                "transcript": cleaned_segments,
                "stats": {
                    "total_tokens": total_tokens,
                    "correction_rate": round(correction_rate, 4),
                    "unique_corrections_applied": len(corrections_accumulator)
                },
                "cleaned_at": datetime.utcnow().isoformat()
            }

            with open(out_path, "w") as f:
                json.dump(output, f, indent=2)

            # Log corrections
            for entry in corrections_accumulator.values():
                with open(CORRECTIONS_LOG, "a") as f:
                    f.write(json.dumps(entry) + "\n")

            print(f"{video_id} — {total_tokens} tokens, "
                  f"correction_rate={correction_rate:.2%}, "
                  f"unique_fixes={len(corrections_accumulator)}")
            total_cleaned += 1

        except Exception as e:
            log_failure(video_id, "clean", e)
            total_failed += 1

    print(f"\nStage 2 done. Cleaned={total_cleaned} Skipped={total_skipped} Failed={total_failed}")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    main()
