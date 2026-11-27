import pytest

from src.transcript.extractor import TranscriptError, extract_video_id, manual_transcript_segments


@pytest.mark.parametrize(
    "url, expected",
    [
        ("https://www.youtube.com/watch?v=dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("https://youtu.be/dQw4w9WgXcQ?t=12", "dQw4w9WgXcQ"),
        ("https://www.youtube.com/shorts/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
        ("youtube.com/embed/dQw4w9WgXcQ", "dQw4w9WgXcQ"),
    ],
)
def test_extract_video_id(url, expected):
    assert extract_video_id(url) == expected


def test_extract_video_id_rejects_non_youtube_url():
    with pytest.raises(ValueError):
        extract_video_id("https://example.com/video")


def test_manual_transcript_segments_have_no_timestamps():
    segments = manual_transcript_segments("  Hello   world. ")
    assert segments == [{"text": "Hello world.", "start": None, "duration": None, "end": None}]


def test_manual_transcript_rejects_empty_text():
    with pytest.raises(TranscriptError):
        manual_transcript_segments("   ")
