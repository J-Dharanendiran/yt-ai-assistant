"""Clean transcript segments and create overlapping, timestamped chunks."""

from __future__ import annotations

import re


def clean_text(text: str) -> str:
    """Normalize whitespace without removing meaningful punctuation."""
    return re.sub(r"\s+", " ", str(text or "")).strip()


def chunk_transcript(
    segments: list[dict],
    chunk_size: int = 800,
    overlap: int = 120,
) -> list[dict]:
    """Create overlapping text chunks while retaining approximate timestamps.

    Transcript segment timestamps apply to the segment as a whole. When a
    segment contains multiple words, its duration is distributed evenly over
    those words to give each resulting chunk an approximate time range.
    """
    if chunk_size < 1:
        raise ValueError("chunk_size must be greater than zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between zero and chunk_size - 1.")

    words: list[dict] = []
    for segment in segments:
        text = clean_text(segment.get("text", ""))
        if not text:
            continue

        tokens = text.split(" ")
        start = segment.get("start")
        end = segment.get("end")
        duration = segment.get("duration")

        if start is not None and end is None and duration is not None:
            end = float(start) + float(duration)

        for index, token in enumerate(tokens):
            if start is None or end is None:
                word_start = None
                word_end = None
            else:
                total = max(len(tokens), 1)
                span = max(float(end) - float(start), 0.0)
                word_start = float(start) + span * index / total
                word_end = float(start) + span * (index + 1) / total

            words.append({"text": token, "start": word_start, "end": word_end})

    if not words:
        return []

    chunks: list[dict] = []
    start_index = 0
    while start_index < len(words):
        end_index = start_index
        current_length = 0

        while end_index < len(words):
            token_length = len(words[end_index]["text"])
            proposed_length = current_length + (1 if end_index > start_index else 0) + token_length
            if proposed_length > chunk_size and end_index > start_index:
                break
            current_length = proposed_length
            end_index += 1
            if current_length >= chunk_size:
                break

        selected = words[start_index:end_index]
        chunk_text = " ".join(item["text"] for item in selected).strip()
        valid_starts = [item["start"] for item in selected if item["start"] is not None]
        valid_ends = [item["end"] for item in selected if item["end"] is not None]

        chunks.append(
            {
                "chunk_id": len(chunks),
                "text": chunk_text,
                "start": min(valid_starts) if valid_starts else None,
                "end": max(valid_ends) if valid_ends else None,
            }
        )

        if end_index >= len(words):
            break

        if overlap == 0:
            start_index = end_index
            continue

        # Move the next window back by approximately `overlap` characters.
        next_start = end_index
        overlap_length = 0
        while next_start > start_index and overlap_length < overlap:
            next_start -= 1
            overlap_length += len(words[next_start]["text"]) + 1

        # Guarantee forward progress even when one token is longer than the
        # configured chunk size.
        start_index = max(next_start, start_index + 1)

    return chunks
