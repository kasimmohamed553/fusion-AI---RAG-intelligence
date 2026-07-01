# 🔮 Fusion AI

A **local, privacy-first RAG (Retrieval-Augmented Generation) chat app** — powered by Ollama, Flask, and ChromaDB. Upload your own documents and chat with them using a locally running AI model. Nothing ever leaves your machine.

![Python](https://img.shields.io/badge/Python-3.10%2B-blue?style=flat-square)
![Flask](https://img.shields.io/badge/Backend-Flask-lightgrey?style=flat-square)
![Ollama](https://img.shields.io/badge/LLM-Ollama-black?style=flat-square)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-green?style=flat-square)

---

## ✨ Features

- 🔒 **100% local** — no API keys, no cloud, no data sent anywhere
- 📄 **Document upload** — supports `.txt`, `.md`, and `.pdf` files
- 🔍 **RAG-powered answers** — retrieves the most relevant chunks from your documents before answering
- 🤖 **Model switcher** — pick any model you've pulled in Ollama (phi3, qwen2.5, gemma2, etc.)
- 🗂️ **Knowledge base manager** — add and delete documents from the sidebar
- 💬 **ChatGPT-style UI** — clean dark interface with collapsible sidebar and source citations

---

## 🛠️ Tech Stack

| Layer | Tool |
|---|---|
| Frontend | HTML + CSS + Vanilla JS |
| Backend | Python + Flask |
| LLM Serving | [Ollama](https://ollama.com) |
| Embeddings | `nomic-embed-text` (via Ollama) |
| Vector Store | [ChromaDB](https://www.trychroma.com) |
| PDF Parsing | `pypdf` |

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher → https://www.python.org/downloads/
- Ollama → https://ollama.com

---

### Step 1 — Install Ollama
Download and install Ollama from https://ollama.com, then pull the required models:

```bash
ollama pull nomic-embed-text
ollama pull phi3
```

Optionally pull faster/lighter models too:
```bash
ollama pull qwen2.5:1.5b
ollama pull qwen2.5:0.5b
ollama pull gemma2:2b
ollama pull tinyllama
```

---

### Step 2 — Clone the repo
```bash
git clone https://github.com/YOUR_USERNAME/fusion-ai-rag.git
cd fusion-ai-rag
```

---

### Step 3 — Install Python dependencies
```bash
python -m pip install -r requirements.txt
```

---

### Step 4 — Run the backend
```bash
python backend.py
```
This starts Flask on `http://localhost:5000` and creates a local `chroma_db/` folder to persist your vector store between sessions.

---

### Step 5 — Open the app
Open `index.html` in your browser. That's it!

---

## 📁 Project Structure

```
fusion-ai-rag/
├── backend.py          # Flask API — upload, embed, retrieve, chat, models
├── index.html          # Frontend — ChatGPT-style UI
├── requirements.txt    # Python dependencies
├── .gitignore
├── README.md
└── chroma_db/          # Auto-generated at runtime (gitignored)
```

---

## ⚙️ Configuration

All tunable settings are at the top of `backend.py`:

| Variable | Default | Description |
|---|---|---|
| `DEFAULT_CHAT_MODEL` | `qwen2.5:1.5b` | Default model used for chat |
| `EMBED_MODEL` | `nomic-embed-text` | Embedding model |
| `CHUNK_SIZE` | `800` | Characters per document chunk |
| `CHUNK_OVERLAP` | `150` | Overlap between chunks |
| `TOP_K` | `4` | Number of chunks retrieved per query |
| `MAX_OUTPUT_TOKENS` | `300` | Max tokens in each response |
| `ENABLE_AUDIO` | `False` | Enable voice/audio file uploads |

---

## 🗣️ Voice / Audio Support (Optional)

Audio upload support is built in but disabled by default (requires ffmpeg).

To enable it:
1. Install ffmpeg on your system
2. Run `python -m pip install faster-whisper`
3. Set `ENABLE_AUDIO = True` in `backend.py`

Supported audio formats: `.mp3`, `.wav`, `.m4a`, `.ogg`, `.flac`, `.webm`, `.mp4`

---

## 🧠 How It Works

```
Upload file → chunk text → embed chunks (nomic-embed-text) → store in ChromaDB
                                                                      ↓
User asks question → embed question → retrieve top-K matching chunks
                                                                      ↓
                          Build prompt (question + context) → send to Ollama
                                                                      ↓
                                              Answer returned with source files cited
```

---

## 📦 API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/chat` | Send a message and get a RAG-powered response |
| `POST` | `/upload` | Upload and index a document |
| `GET` | `/documents` | List all indexed documents |
| `DELETE` | `/documents/<filename>` | Remove a document from the knowledge base |
| `GET` | `/models` | List all locally available Ollama models |

---

## 📝 License

MIT — free to use, modify, and share.

---

## 🙌 Credits

Built with [Ollama](https://ollama.com), [ChromaDB](https://www.trychroma.com), and [Flask](https://flask.palletsprojects.com).
