"""Premium Streamlit interface for the YouTube Video Intelligence Assistant."""

from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from src.embeddings.embedder import Embedder
from src.llm.ollama_client import OllamaClient, OllamaServiceError
from src.processing.chunker import chunk_transcript
from src.retrieval.vector_store import VectorStore
from src.services.history_store import (
    delete_analysis, get_analysis, history_stats, initialize_history,
    list_analyses, save_analysis, toggle_favorite,
)
from src.services.qa_service import answer_question
from src.services.summarizer import summarize_video
from src.transcript.extractor import (
    TranscriptError, extract_video_id, fetch_transcript, manual_transcript_segments,
)

DEFAULT_OLLAMA_HOST = os.getenv("OLLAMA_HOST", "http://localhost:11434")
DEFAULT_CHAT_MODEL = os.getenv("OLLAMA_CHAT_MODEL", "gemma4:e4b")
DEFAULT_EMBED_MODEL = os.getenv("OLLAMA_EMBED_MODEL", "nomic-embed-text:latest")
HERO_IMAGE = Path(__file__).parent / "assets" / "youtube_hero.jpeg"

st.set_page_config(page_title="ReelMind · Video Intelligence", page_icon="▶️", layout="wide")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Space+Grotesk:wght@500;600;700&display=swap');
:root { --accent:#ff4d5a; --muted:#9ca3af; }
html, body, [class*="css"] { font-family:'DM Sans',sans-serif; }
.stApp { background: radial-gradient(ellipse at 12% 0%, #25202a 0%, #111318 43%, #0d0f13 100%); }
.block-container { max-width: 1280px; padding-top: 2rem; padding-bottom: 4rem; }
h1,h2,h3 { font-family:'Space Grotesk',sans-serif !important; letter-spacing:-.035em; }
[data-testid="stSidebar"] { background:rgba(15,17,22,.96); border-right:1px solid rgba(255,255,255,.07); }
[data-testid="stSidebar"] .block-container { padding-top:1.5rem; }
.hero { border:1px solid rgba(255,255,255,.1); border-radius:24px; padding:30px 32px; background:linear-gradient(120deg,rgba(40,31,39,.96),rgba(25,28,37,.94)); box-shadow:0 20px 70px rgba(0,0,0,.22); }
.eyebrow { color:#ff8189; text-transform:uppercase; letter-spacing:.16em; font-size:.72rem; font-weight:700; }
.hero-title { font-family:'Space Grotesk',sans-serif; font-size:2.5rem; line-height:1.08; font-weight:700; margin:.55rem 0 .75rem; color:#fff; }
.hero-copy { color:#b7bbc5; font-size:1rem; max-width:620px; line-height:1.7; }
.pill { display:inline-block; padding:6px 11px; border-radius:999px; background:rgba(255,77,90,.12); color:#ff9299; border:1px solid rgba(255,77,90,.25); font-size:.75rem; margin:4px 5px 0 0; }
.section-kicker { color:#ff858d; font-size:.72rem; font-weight:700; letter-spacing:.13em; text-transform:uppercase; margin-bottom:5px; }
.panel { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.085); border-radius:18px; padding:18px 20px; height:100%; }
.metric { background:rgba(255,255,255,.045); border:1px solid rgba(255,255,255,.08); border-radius:16px; padding:17px 18px; }
.metric-label { color:#a3a8b3; font-size:.78rem; }
.metric-value { font-family:'Space Grotesk',sans-serif; color:#fff; font-size:1.8rem; font-weight:700; margin-top:3px; }
div.stButton > button[kind="primary"] { background:linear-gradient(100deg,#ff4d5a,#df354c); border:0; border-radius:11px; font-weight:700; min-height:2.8rem; }
div.stButton > button { border-radius:10px; }
.stTextInput input, .stTextArea textarea { border-radius:10px !important; }
[data-testid="stMetric"] { background:rgba(255,255,255,.045); padding:14px 16px; border:1px solid rgba(255,255,255,.08); border-radius:14px; }
[data-testid="stTabs"] button { font-weight:600; }
hr { border-color:rgba(255,255,255,.09); }
.small-muted { color:#9ca3af; font-size:.82rem; }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_ollama_client(host: str, chat_model: str, embedding_model: str) -> OllamaClient:
    return OllamaClient(host=host, chat_model=chat_model, embedding_model=embedding_model)


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    minutes, seconds_part = divmod(total, 60)
    hours, minutes = divmod(minutes, 60)
    return f"{hours:02d}:{minutes:02d}:{seconds_part:02d}" if hours else f"{minutes:02d}:{seconds_part:02d}"


def render_sources(sources: list[dict], video_url: str | None = None) -> None:
    if not sources:
        st.caption("No transcript sources were retrieved.")
        return
    for index, source in enumerate(sources, start=1):
        start, end = source.get("start"), source.get("end")
        label = f"Source {index}"
        if start is not None and end is not None:
            stamp = f"{format_timestamp(start)}–{format_timestamp(end)}"
            if video_url:
                try:
                    video_id = extract_video_id(video_url)
                    label += f" · [{stamp}](https://www.youtube.com/watch?v={video_id}&t={int(start)}s)"
                except ValueError:
                    label += f" · {stamp}"
            else:
                label += f" · {stamp}"
        with st.expander(label):
            st.write(source.get("text", ""))


def set_active_analysis(item: dict, client: OllamaClient) -> None:
    chunks = item["chunks"]
    embedder = Embedder(client)
    embeddings = embedder.embed_chunks(chunks)
    vector_store = VectorStore()
    vector_store.build(chunks, embeddings)
    st.session_state.update({
        "summary": item["summary"], "chunks": chunks, "vector_store": vector_store,
        "embedder": embedder, "ollama_client": client, "video_url": item.get("video_url"),
        "input_label": item["source_label"], "transcript_text": item["transcript_text"],
        "chat_messages": [], "analyzed": True, "active_history_id": item["id"],
    })


def init_state() -> None:
    initialize_history()
    defaults = {
        "summary": None, "chunks": [], "vector_store": None, "embedder": None,
        "ollama_client": None, "video_url": None, "input_label": None,
        "transcript_text": "", "chat_messages": [], "analyzed": False,
        "active_history_id": None, "page": "Studio",
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


def render_brand() -> None:
    st.markdown("<div style='font-family:Space Grotesk;font-size:1.45rem;font-weight:700'>▶ <span style='color:#ff626d'>Reel</span>Mind</div><div class='small-muted'>VIDEO INTELLIGENCE STUDIO</div>", unsafe_allow_html=True)


def render_sidebar() -> tuple[str, str, str, str]:
    with st.sidebar:
        render_brand()
        st.markdown("<br>", unsafe_allow_html=True)
        page = st.radio("WORKSPACE", ["Studio", "Your library"], label_visibility="visible", index=0 if st.session_state.page == "Studio" else 1)
        st.session_state.page = page
        st.divider()
        st.markdown("**LOCAL AI CONFIGURATION**")
        host = st.text_input("Ollama host", value=DEFAULT_OLLAMA_HOST)
        chat_model = st.text_input("Chat model", value=DEFAULT_CHAT_MODEL)
        embed_model = st.text_input("Embedding model", value=DEFAULT_EMBED_MODEL)
        st.caption("Runs locally through Ollama.")
        st.divider()
        stats = history_stats()
        st.markdown("**YOUR ACTIVITY**")
        st.caption(f"{stats['total']} videos analyzed · {stats['favorites']} saved favorites")
        st.markdown("<div class='small-muted'>Your analysis history is stored locally on this computer.</div>", unsafe_allow_html=True)
    return page, host.strip(), chat_model.strip(), embed_model.strip()


def render_hero() -> None:
    left, right = st.columns([1.55, 1], vertical_alignment="center")
    with left:
        st.markdown("""
        <div class='hero'>
          <div class='eyebrow'>Your personal video knowledge hub</div>
          <div class='hero-title'>Watch less.<br><span style='color:#ff6974'>Understand more.</span></div>
          <div class='hero-copy'>Turn long YouTube videos into clear summaries, useful takeaways and answers you can actually search.</div>
          <div style='margin-top:15px'><span class='pill'>LOCAL AI</span><span class='pill'>SMART SUMMARIES</span><span class='pill'>ASK YOUR VIDEO</span></div>
        </div>
        """, unsafe_allow_html=True)
    with right:
        if HERO_IMAGE.exists():
            st.image(str(HERO_IMAGE), use_container_width=True)
        st.markdown("<div class='small-muted' style='text-align:center'>Your videos, transformed into knowledge.</div>", unsafe_allow_html=True)


def analyze_input(input_method: str, video_url: str, pasted_text: str, host: str, chat_model: str, embed_model: str) -> None:
    st.session_state.analyzed = False
    st.session_state.summary = None
    st.session_state.chat_messages = []
    try:
        client = get_ollama_client(host, chat_model, embed_model)
        with st.status("Preparing your video analysis...", expanded=True) as status:
            st.write("Checking Ollama and configured models...")
            client.validate_models()
            if input_method == "YouTube URL":
                video_id = extract_video_id(video_url)
                st.write("Fetching available captions...")
                segments = fetch_transcript(video_id)
                active_url = video_url.strip()
                label = f"YouTube video · {video_id}"
            else:
                st.write("Preparing pasted transcript...")
                segments = manual_transcript_segments(pasted_text)
                active_url = None
                label = "Pasted transcript"
            st.write("Cleaning transcript and creating timestamped chunks...")
            chunks = chunk_transcript(segments, chunk_size=800, overlap=120)
            if not chunks:
                raise TranscriptError("No usable transcript text was found.")
            st.write("Generating summary and key insights with Gemma...")
            summary = summarize_video(chunks, client)
            st.write("Generating Nomic embeddings and building the search index...")
            embedder = Embedder(client)
            vector_store = VectorStore()
            vector_store.build(chunks, embedder.embed_chunks(chunks))
            transcript_text = "\n".join(segment["text"] for segment in segments)
            history_id = save_analysis(
                title=summary.get("title", "Video summary"), source_label=label,
                video_url=active_url, summary=summary, chunks=chunks,
                transcript_text=transcript_text,
            )
            st.session_state.update({
                "summary": summary, "chunks": chunks, "vector_store": vector_store,
                "embedder": embedder, "ollama_client": client, "video_url": active_url,
                "input_label": label, "transcript_text": transcript_text,
                "chat_messages": [], "analyzed": True, "active_history_id": history_id,
            })
            status.update(label="Your video is ready.", state="complete", expanded=False)
        st.toast("Analysis saved to your library", icon="✨")
    except (ValueError, TranscriptError, OllamaServiceError, RuntimeError) as exc:
        st.error(str(exc))
    except Exception as exc:
        st.error(f"Something went wrong while analyzing the video: {exc}")


def render_studio(host: str, chat_model: str, embed_model: str) -> None:
    render_hero()
    st.markdown("<div style='height:18px'></div>", unsafe_allow_html=True)
    stats = history_stats()
    a, b, c = st.columns(3)
    a.metric("Videos in your library", stats["total"])
    b.metric("Saved favorites", stats["favorites"])
    c.metric("AI models", "2 local", help="Gemma for generation and Nomic for embeddings")

    st.markdown("<div class='section-kicker'>START CREATING</div>", unsafe_allow_html=True)
    st.subheader("Analyze a video")
    input_method = st.radio("Transcript source", ["YouTube URL", "Paste transcript"], horizontal=True, label_visibility="collapsed")
    video_url, pasted_text = "", ""
    if input_method == "YouTube URL":
        video_url = st.text_input("YouTube video URL", placeholder="Paste a YouTube link here…", label_visibility="collapsed")
    else:
        pasted_text = st.text_area("Transcript", placeholder="Paste your transcript here…", height=130, label_visibility="collapsed")
    if st.button("✨  Analyze video", type="primary", use_container_width=True):
        analyze_input(input_method, video_url, pasted_text, host, chat_model, embed_model)

    if st.session_state.analyzed:
        st.divider()
        st.markdown("<div class='section-kicker'>YOUR ANALYSIS</div>", unsafe_allow_html=True)
        render_analysis()
    else:
        st.markdown("<div class='section-kicker'>EXPLORE WHAT YOU CAN DO</div>", unsafe_allow_html=True)
        cards = st.columns(3)
        features = [("✦", "Instant summaries", "Turn lengthy lectures into concise, structured notes."), ("⌕", "Ask anything", "Find explanations and details inside the transcript."), ("◷", "Jump to moments", "Use source timestamps to revisit the important parts.")]
        for col, (icon, title, copy) in zip(cards, features):
            with col:
                st.markdown(f"<div class='panel'><div style='font-size:1.5rem;color:#ff707a'>{icon}</div><b>{title}</b><p class='small-muted'>{copy}</p></div>", unsafe_allow_html=True)
        recent = list_analyses()[:3]
        if recent:
            st.markdown("<br><div class='section-kicker'>PICK UP WHERE YOU LEFT OFF</div>", unsafe_allow_html=True)
            for item in recent:
                left, right = st.columns([5, 1])
                left.markdown(f"**{item['title']}**  \n<span class='small-muted'>{item['created_at'][:16]} · {item['source_label']}</span>", unsafe_allow_html=True)
                if right.button("Open", key=f"recent_{item['id']}"):
                    load_history_item(item['id'], host, chat_model, embed_model)


def render_analysis() -> None:
    summary = st.session_state.summary
    title_col, action_col = st.columns([5, 1])
    title_col.subheader(summary.get("title", "Video summary"))
    if st.session_state.video_url:
        title_col.markdown(f"[Open original video ↗]({st.session_state.video_url})")
    history_id = st.session_state.active_history_id
    if history_id and action_col.button("☆ Save", key="favorite_active"):
        toggle_favorite(history_id)
        st.toast("Library favorite updated")
    summary_tab, chat_tab, transcript_tab = st.tabs(["✦  Summary & insights", "⌕  Ask your video", "▤  Transcript"])
    with summary_tab:
        st.markdown("<div class='panel'>", unsafe_allow_html=True)
        st.markdown("**THE BIG PICTURE**")
        st.write(summary.get("overview", ""))
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<br>", unsafe_allow_html=True)
        left, right = st.columns(2)
        with left:
            st.markdown("#### Main topics")
            for topic in summary.get("main_topics", []):
                st.markdown(f"- {topic}")
        with right:
            st.markdown("#### Key takeaways")
            for takeaway in summary.get("key_takeaways", []):
                st.markdown(f"- {takeaway}")
        st.markdown("#### Questions worth exploring")
        for question in summary.get("suggested_questions", []):
            st.markdown(f"- {question}")
    with chat_tab:
        st.caption("Answers are generated from the transcript passages retrieved for your question.")
        for message in st.session_state.chat_messages:
            with st.chat_message(message["role"]):
                st.markdown(message["content"])
                if message["role"] == "assistant" and message.get("sources"):
                    with st.expander("View transcript sources"):
                        render_sources(message["sources"], st.session_state.video_url)
        question = st.chat_input("Ask something about this video…")
        if question:
            st.session_state.chat_messages.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.markdown(question)
            with st.chat_message("assistant"):
                with st.spinner("Finding the most relevant moments…"):
                    try:
                        result = answer_question(question, st.session_state.embedder,
                                                 st.session_state.vector_store,
                                                 st.session_state.ollama_client, top_k=4)
                        st.markdown(result["answer"])
                        if result["sources"]:
                            with st.expander("View transcript sources", expanded=True):
                                render_sources(result["sources"], st.session_state.video_url)
                        st.session_state.chat_messages.append({"role": "assistant", "content": result["answer"], "sources": result["sources"]})
                    except Exception as exc:
                        error = f"I couldn't answer that question: {exc}"
                        st.error(error)
                        st.session_state.chat_messages.append({"role": "assistant", "content": error, "sources": []})
        if st.button("Clear conversation", key="clear_chat"):
            st.session_state.chat_messages = []
            st.rerun()
    with transcript_tab:
        st.text_area("Transcript", value=st.session_state.transcript_text,
                     height=420, disabled=True, label_visibility="collapsed")


def load_history_item(analysis_id: int, host: str, chat_model: str, embed_model: str) -> None:
    try:
        item = get_analysis(analysis_id)
        if item is None:
            st.warning("That history item no longer exists.")
            return
        client = get_ollama_client(host, chat_model, embed_model)
        with st.spinner("Restoring this video and rebuilding its local search index…"):
            client.validate_models()
            set_active_analysis(item, client)
        st.session_state.page = "Studio"
        st.rerun()
    except Exception as exc:
        st.error(f"Could not reopen this analysis: {exc}")


def render_library(host: str, chat_model: str, embed_model: str) -> None:
    st.markdown("<div class='section-kicker'>YOUR PERSONAL KNOWLEDGE BASE</div>", unsafe_allow_html=True)
    st.title("Your library")
    st.caption("Every analyzed video is saved locally so you can revisit its summary whenever you need it.")
    stats = history_stats()
    total_col, fav_col = st.columns(2)
    total_col.metric("All analyses", stats["total"])
    fav_col.metric("Favorites", stats["favorites"])
    search_col, filter_col = st.columns([3, 1])
    search = search_col.text_input("Search library", placeholder="Search by video title…")
    favorites_only = filter_col.toggle("Favorites only")
    items = list_analyses(search, favorites_only)
    if not items:
        st.info("No saved videos found. Analyze a YouTube video in Studio and it will appear here.")
        return
    for item in items:
        with st.container(border=True):
            title_col, meta_col = st.columns([4, 1])
            title_col.markdown(f"### {item['title']}")
            title_col.caption(f"{item['created_at'][:16]} · {item['source_label']}")
            meta_col.markdown("<div style='text-align:right;color:#ff8b92'>★ FAVORITE</div>" if item["is_favorite"] else "<div style='text-align:right;color:#9ca3af'>VIDEO NOTE</div>", unsafe_allow_html=True)
            action_open, action_fav, action_delete = st.columns([1, 1, 1])
            if action_open.button("Open analysis", key=f"open_{item['id']}", type="primary"):
                load_history_item(item["id"], host, chat_model, embed_model)
            if action_fav.button("★ / ☆", key=f"fav_{item['id']}"):
                toggle_favorite(item["id"])
                st.rerun()
            if action_delete.button("Delete", key=f"delete_{item['id']}"):
                delete_analysis(item["id"])
                st.rerun()


def main() -> None:
    init_state()
    page, host, chat_model, embed_model = render_sidebar()
    if page == "Your library":
        render_library(host, chat_model, embed_model)
    else:
        render_studio(host, chat_model, embed_model)


if __name__ == "__main__":
    main()
