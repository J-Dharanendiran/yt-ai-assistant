# 🎬 ReelMind — YouTube Video Intelligence Assistant

A local AI application that turns YouTube transcripts into structured summaries and searchable knowledge. Analyze a video, review its key takeaways, ask questions grounded in the transcript, and revisit previous analyses from a local library.

## ✨ Features

- 🎨 Premium Streamlit interface with the supplied YouTube-themed hero image.
- 📝 Extracts available English YouTube captions, with manual transcript fallback.
- ✂️ Cleans and splits transcripts while preserving available timestamps.
- 🧠 Generates a structured summary, main topics, key takeaways, and suggested questions with Gemma through Ollama.
- 🔢 Embeds transcript chunks with Nomic Embed Text through Ollama.
- 🔍 Retrieves relevant chunks using FAISS cosine similarity.
- 💬 Answers questions using retrieved transcript context and displays source timestamps.
- 💾 Saves analyzed videos, summaries, transcript chunks, and favorite status in a local SQLite history database.
- 📚 Search, reopen, favorite, and delete saved analyses from **Your library**. Reopening an analysis rebuilds its in-memory FAISS index.
---
<img width="1535" height="693" alt="proof 1" src="https://github.com/user-attachments/assets/c12d5cf4-a12e-4717-bbfe-a7bc33b01a21" />

---
<img width="1535" height="696" alt="proof 2" src="https://github.com/user-attachments/assets/6fae53a1-df4d-4f31-9bf0-8e56e600215b" />

---

<img width="1533" height="615" alt="proof 3" src="https://github.com/user-attachments/assets/daa5a084-f04b-40f5-a462-f7e87bf0db17" />

---



## 🛠️ Technology

- 🐍 Python 3.12+
- 🎈 Streamlit
- 📺 `youtube-transcript-api`
- 🦙 Ollama: `gemma4:e4b` and `nomic-embed-text:latest`
- 🔢 NumPy and FAISS
- 🗄️ SQLite (Python standard library)
- 🧪 pytest

## 📋 Prerequisites

1. Python 3.12 or later.
2. Ollama installed and running.
3. Models available locally:

   ```powershell
   ollama list
   ```

   Expected model names (editable in the app sidebar):
   - `gemma4:e4b`
   - `nomic-embed-text:latest`

## 💻 Windows Setup

Open PowerShell in the project folder:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, run this in the same PowerShell window and activate again:

```powershell
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\.venv\Scripts\Activate.ps1
```

Start Ollama, then launch the application:

```powershell
streamlit run app.py
```

Open the local URL printed by Streamlit, normally `http://localhost:8501`.

## 🐳 Run with Docker (Recommended)

This project is a single Streamlit application. It does not require a separate API/backend container. Docker runs Streamlit; Ollama continues running on the host machine and provides the local chat and embedding models.

### 📋 Prerequisites

- Docker Desktop installed and running (with the Linux container engine).
- Ollama installed and running on the host.
- The required models downloaded on the host:

  ```powershell
  ollama pull gemma4:e4b
  ollama pull nomic-embed-text:latest
  ollama list
  ```

### 🚀 Start the Application

From the project root, run:

```powershell
docker compose up --build -d
```

Open **http://localhost:8501**. Check container startup and health with:

```powershell
docker compose ps
docker compose logs -f reelmind
```

Stop the application with:

```powershell
docker compose down
```

### 🔌 Ollama Connectivity

The container uses `http://host.docker.internal:11434` to reach Ollama on the Windows host. If the app reports that Ollama is unreachable, ensure Ollama is running and listening on an interface reachable from Docker. On Windows, if needed, quit the Ollama tray application and start Ollama from PowerShell with:

```powershell
$env:OLLAMA_HOST = "0.0.0.0:11434"
ollama serve
```

Allow the connection through Windows Firewall only for the Docker/host network as appropriate for your machine. Binding Ollama to `0.0.0.0` makes it listen on all network interfaces; do not do this on an untrusted network. The Compose configuration can be overridden with an `.env` file, for example:

```dotenv
OLLAMA_HOST=http://host.docker.internal:11434
OLLAMA_CHAT_MODEL=gemma4:e4b
OLLAMA_EMBED_MODEL=nomic-embed-text:latest
```

### 💾 Persistent Data

The Compose file bind-mounts `./data` to `/app/data`. SQLite analysis history therefore remains in `data/history.db` on the host when the container is recreated or upgraded. FAISS indexes are built in memory and reconstructed from saved transcript chunks when an analysis is reopened; they are not persisted as separate index files.

### 🧪 Run Tests in the Docker Image

```powershell
docker compose run --rm --no-deps reelmind python -m pytest -q
```

The tests are unit tests and do not require Ollama to be running.

## 📖 How to Use

1. 🔗 Open **Studio** and paste a YouTube URL, or choose **Paste transcript**.
2. ⚙️ Select **Analyze video** and wait for transcript processing, summarization, embedding, and indexing.
3. 📊 Review the overview, main topics, key takeaways, and suggested questions.
4. 💬 Open **Ask your video** to ask questions grounded in transcript passages.
5. 📚 Open **Your library** to search previous analyses, reopen one, mark favorites, or delete entries.

History is stored locally in `data/history.db`. The database is created automatically after the first successful analysis. It is excluded from Git by `.gitignore`.

## ⚙️ Configuration

The sidebar lets you change the Ollama host and model names. Defaults:

- 🌐 Ollama host: `http://localhost:11434`
- 🧠 Chat model: `gemma4:e4b`
- 🔢 Embedding model: `nomic-embed-text:latest`

Nomic uses `search_document:` for transcript chunks and `search_query:` for questions. The FAISS index is kept in memory and rebuilt when a saved analysis is reopened.

## 🧪 Run Tests

```powershell
python -m pytest -q
```

Unit tests do not require a running Ollama service or live YouTube request. The application does require Ollama and transcript access for URL-based analysis.

## 📁 Project Structure

```text
youtube-ai-assistant/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   └── youtube_hero.jpeg
├── data/                         # Local SQLite history (created at runtime)
├── src/
│   ├── transcript/extractor.py
│   ├── processing/chunker.py
│   ├── llm/ollama_client.py
│   ├── embeddings/embedder.py
│   ├── retrieval/vector_store.py
│   └── services/
│       ├── history_store.py
│       ├── summarizer.py
│       └── qa_service.py
└── tests/
    ├── test_extractor.py
    ├── test_chunker.py
    ├── test_embeddings.py
    ├── test_ollama_client.py
    ├── test_vector_store.py
    ├── test_summarizer.py
    ├── test_qa.py
    └── test_history_store.py
```

## ⚠️ Limitations

- The app extracts available captions; it does not download or transcribe audio.
- Automatic transcript retrieval currently requests English captions.
- Manually pasted transcripts do not have source timestamps.
- Summary and answer quality depend on transcript quality and local model output.
- The app is designed for personal/local use, not multi-user production deployment.
