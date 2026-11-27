"""Generate a structured video summary using a map-reduce LLM workflow."""

from __future__ import annotations

import json


class SummaryError(RuntimeError):
    """Raised when a usable structured summary cannot be generated."""


def _group_chunks(chunks: list[dict], max_chars: int = 4500) -> list[list[dict]]:
    groups: list[list[dict]] = []
    current: list[dict] = []
    current_size = 0

    for chunk in chunks:
        text = chunk.get("text", "")
        if current and current_size + len(text) > max_chars:
            groups.append(current)
            current = []
            current_size = 0
        current.append(chunk)
        current_size += len(text)

    if current:
        groups.append(current)
    return groups


def _parse_json_object(raw: str) -> dict:
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        start = raw.find("{")
        end = raw.rfind("}")
        if start < 0 or end <= start:
            raise SummaryError("Gemma did not return valid structured summary data.")
        try:
            parsed = json.loads(raw[start : end + 1])
        except json.JSONDecodeError as exc:
            raise SummaryError("Gemma returned malformed summary JSON. Try analyzing the video again.") from exc

    if not isinstance(parsed, dict):
        raise SummaryError("Gemma returned summary data in an unexpected format.")
    return parsed


def _as_string_list(value) -> list[str]:
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    if isinstance(value, str) and value.strip():
        return [value.strip()]
    return []


def summarize_video(chunks: list[dict], ollama_client) -> dict:
    """Summarize a transcript in groups, then synthesize the final output."""
    if not chunks:
        raise SummaryError("There is no transcript content to summarize.")

    partial_summaries: list[str] = []
    for group_number, group in enumerate(_group_chunks(chunks), start=1):
        transcript_text = "\n".join(chunk["text"] for chunk in group)
        prompt = f"""You are summarizing part {group_number} of a YouTube transcript.
Write a concise, factual summary of the content below. Preserve important names,
terms, explanations and examples. Do not add facts that are not in the transcript.

TRANSCRIPT:
{transcript_text}

PART SUMMARY:"""
        partial_summaries.append(ollama_client.generate(prompt, temperature=0.2))

    combined = "\n\n".join(
        f"Part {index}: {summary}" for index, summary in enumerate(partial_summaries, start=1)
    )
    final_prompt = f"""Create a useful study summary from the transcript summaries below.
Return a JSON object with exactly these keys:
- title: a short descriptive title
- overview: one concise paragraph
- main_topics: an array of 3 to 7 important topics
- key_takeaways: an array of 4 to 8 practical or factual takeaways
- suggested_questions: an array of 3 to 5 questions answerable from the transcript

Use only the information in the supplied summaries. Do not invent details.
Return valid JSON only.

TRANSCRIPT SUMMARIES:
{combined}
"""
    raw_result = ollama_client.generate(final_prompt, json_mode=True, temperature=0.1)
    data = _parse_json_object(raw_result)

    result = {
        "title": str(data.get("title", "Video summary")).strip() or "Video summary",
        "overview": str(data.get("overview", "")).strip(),
        "main_topics": _as_string_list(data.get("main_topics")),
        "key_takeaways": _as_string_list(data.get("key_takeaways")),
        "suggested_questions": _as_string_list(data.get("suggested_questions")),
    }

    if not result["overview"]:
        raise SummaryError("Gemma returned a summary without an overview. Try again.")
    if not result["key_takeaways"]:
        result["key_takeaways"] = result["main_topics"][:]
    return result
