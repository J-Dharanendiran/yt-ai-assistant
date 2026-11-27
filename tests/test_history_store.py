from src.services import history_store


def test_save_list_get_favorite_and_delete(tmp_path, monkeypatch):
    monkeypatch.setattr(history_store, "DB_PATH", tmp_path / "history.db")
    history_id = history_store.save_analysis(
        title="Intro to RAG",
        source_label="YouTube video · abc123",
        video_url="https://youtu.be/abcdefghijk",
        summary={"title": "Intro to RAG", "overview": "A test summary."},
        chunks=[{"text": "RAG retrieves context.", "start": 1.0, "end": 3.0}],
        transcript_text="RAG retrieves context.",
    )

    records = history_store.list_analyses()
    assert len(records) == 1
    assert records[0]["title"] == "Intro to RAG"
    assert history_store.history_stats() == {"total": 1, "favorites": 0}

    item = history_store.get_analysis(history_id)
    assert item["summary"]["overview"] == "A test summary."
    assert item["chunks"][0]["start"] == 1.0

    history_store.toggle_favorite(history_id)
    assert history_store.history_stats() == {"total": 1, "favorites": 1}
    assert len(history_store.list_analyses(favorites_only=True)) == 1
    assert len(history_store.list_analyses(search="RAG")) == 1

    history_store.delete_analysis(history_id)
    assert history_store.history_stats() == {"total": 0, "favorites": 0}
