from src.processing.chunker import chunk_transcript


def test_chunk_transcript_returns_chunks_with_timestamps():
    segments = [
        {"text": "one two three four five", "start": 0.0, "duration": 5.0, "end": 5.0},
        {"text": "six seven eight nine ten", "start": 5.0, "duration": 5.0, "end": 10.0},
    ]

    chunks = chunk_transcript(segments, chunk_size=22, overlap=5)

    assert len(chunks) >= 2
    assert chunks[0]["start"] == 0.0
    assert all(chunk["start"] is not None for chunk in chunks)
    assert all(chunk["end"] is not None for chunk in chunks)
    assert all(chunk["text"] for chunk in chunks)


def test_chunk_transcript_manual_input_has_no_timestamps():
    chunks = chunk_transcript(
        [{"text": "This is a manually pasted transcript without timestamps.", "start": None, "end": None}],
        chunk_size=20,
        overlap=4,
    )

    assert chunks
    assert all(chunk["start"] is None and chunk["end"] is None for chunk in chunks)


def test_chunk_transcript_rejects_invalid_overlap():
    try:
        chunk_transcript([{"text": "hello"}], chunk_size=10, overlap=10)
    except ValueError as exc:
        assert "overlap" in str(exc)
    else:
        raise AssertionError("Expected ValueError for invalid overlap")
