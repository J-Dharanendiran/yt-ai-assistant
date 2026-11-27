"""Extract YouTube captions and normalize manually pasted transcripts."""

from __future__ import annotations

import re
from urllib.parse import parse_qs, urlparse


class TranscriptError(RuntimeError):
    """Raised when a YouTube transcript cannot be retrieved or processed."""


_VIDEO_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]{11}$")
_YOUTUBE_HOSTS = {"youtube.com", "www.youtube.com", "m.youtube.com", "youtu.be", "www.youtu.be"}


def extract_video_id(url: str) -> str:
    """Return the 11-character YouTube video ID from a supported URL."""
    if not isinstance(url, str) or not url.strip():
        raise ValueError("Enter a YouTube video URL.")

    candidate = url.strip()
    if "://" not in candidate:
        candidate = f"https://{candidate}"

    parsed = urlparse(candidate)
    host = (parsed.hostname or "").lower()
    if host not in _YOUTUBE_HOSTS:
        raise ValueError("That does not look like a supported YouTube URL.")

    video_id = ""
    if host in {"youtu.be", "www.youtu.be"}:
        video_id = parsed.path.strip("/").split("/")[0]
    elif parsed.path == "/watch":
        video_id = parse_qs(parsed.query).get("v", [""])[0]
    else:
        parts = [part for part in parsed.path.split("/") if part]
        if len(parts) >= 2 and parts[0] in {"shorts", "embed", "live"}:
            video_id = parts[1]

    if not _VIDEO_ID_PATTERN.fullmatch(video_id):
        raise ValueError("Could not find a valid 11-character YouTube video ID in that URL.")

    return video_id


def fetch_transcript(video_id: str, languages: tuple[str, ...] = ("en",)) -> list[dict]:
    """Fetch caption segments for a video using youtube-transcript-api."""
    if not _VIDEO_ID_PATTERN.fullmatch(video_id or ""):
        raise ValueError("A valid YouTube video ID is required.")

    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        fetched = YouTubeTranscriptApi().fetch(video_id, languages=list(languages))
        raw_segments = fetched.to_raw_data()
    except Exception as exc:  # The library exposes several network/caption exceptions.
        raise TranscriptError(
            "Could not retrieve captions for this video. Captions may be disabled, "
            "unavailable in English, or temporarily blocked by YouTube. "
            "Try another video or paste the transcript manually."
        ) from exc

    segments: list[dict] = []
    for item in raw_segments:
        text = str(item.get("text", "")).strip()
        if not text:
            continue
        start = float(item.get("start", 0.0))
        duration = float(item.get("duration", 0.0))
        segments.append(
            {
                "text": text,
                "start": start,
                "duration": duration,
                "end": start + duration,
            }
        )

    if not segments:
        raise TranscriptError("The video returned an empty transcript. Try another video or paste text manually.")

    return segments


def manual_transcript_segments(text: str) -> list[dict]:
    """Convert pasted transcript text into the same segment format.

    Manual transcripts do not contain source timestamps, so start/end are None.
    """
    cleaned = " ".join((text or "").split())
    if not cleaned:
        raise TranscriptError("Paste a transcript before continuing.")

    return [{"text": cleaned, "start": None, "duration": None, "end": None}]
