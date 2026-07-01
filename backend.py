"""
RAG Backend for Phi3 Chat
--------------------------
Supports ingesting .txt/.md and .pdf files into a local Chroma vector store,
using Ollama for both embeddings and generation.

Audio/voice ingestion is supported in code but requires `faster-whisper` +
ffmpeg to be installed (see ENABLE_AUDIO below). It's optional — everything
else works without it.

Requirements (see requirements.txt):
    pip install flask flask-cors chromadb pypdf requests

External requirements:
    - Ollama running locally (https://ollama.com) with these models pulled:
        ollama pull phi3
        ollama pull nomic-embed-text
"""

import os
import uuid
import tempfile

from flask import Flask, request, jsonify
from flask_cors import CORS
import requests
import chromadb

app = Flask(__name__)
CORS(app)

# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
OLLAMA_GENERATE_URL = "http://localhost:11434/api/generate"
OLLAMA_EMBED_URL = "http://localhost:11434/api/embeddings"
OLLAMA_TAGS_URL = "http://localhost:11434/api/tags"
DEFAULT_CHAT_MODEL = "qwen2.5:1.5b"   # used if the frontend doesn't specify a model
MAX_OUTPUT_TOKENS = 300        # caps response length for faster replies
EMBED_MODEL = "nomic-embed-text"   # pull with: ollama pull nomic-embed-text

CHUNK_SIZE = 800        # characters per chunk
CHUNK_OVERLAP = 150      # overlap between chunks
TOP_K = 4                # number of chunks retrieved per query

CHROMA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "chroma_db")
COLLECTION_NAME = "documents"

# Lazy-loaded whisper model (only loaded if an audio file is uploaded).
# Set to False to disable audio support entirely (no faster-whisper/ffmpeg needed).
ENABLE_AUDIO = False
_whisper_model = None


def get_whisper_model():
    global _whisper_model
    if _whisper_model is None:
        from faster_whisper import WhisperModel
        # "base" is a good speed/accuracy tradeoff for local CPU use.
        # Use "small" or "medium" for better accuracy if you have the compute.
        _whisper_model = WhisperModel("base", device="cpu", compute_type="int8")
    return _whisper_model


# ---------------------------------------------------------------------------
# Chroma setup
# ---------------------------------------------------------------------------
chroma_client = chromadb.PersistentClient(path=CHROMA_DIR)
collection = chroma_client.get_or_create_collection(name=COLLECTION_NAME)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def embed_text(text: str):
    """Get an embedding vector from Ollama for a single piece of text."""
    resp = requests.post(
        OLLAMA_EMBED_URL,
        json={"model": EMBED_MODEL, "prompt": text},
        timeout=120,
    )
    resp.raise_for_status()
    return resp.json()["embedding"]


def chunk_text(text: str, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    """Simple sliding-window character chunker."""
    text = text.strip()
    if not text:
        return []

    chunks = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        if end == length:
            break
        start = end - overlap
    return chunks


def extract_text_from_pdf(filepath: str) -> str:
    from pypdf import PdfReader
    reader = PdfReader(filepath)
    pages = []
    for page in reader.pages:
        pages.append(page.extract_text() or "")
    return "\n".join(pages)


def extract_text_from_audio(filepath: str) -> str:
    model = get_whisper_model()
    segments, _info = model.transcribe(filepath)
    return " ".join(seg.text.strip() for seg in segments)


def extract_text(filepath: str, filename: str) -> str:
    ext = filename.lower().rsplit(".", 1)[-1] if "." in filename else ""

    if ext in ("txt", "md", "markdown", "csv"):
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()

    if ext == "pdf":
        return extract_text_from_pdf(filepath)

    if ext in ("mp3", "wav", "m4a", "ogg", "flac", "webm", "mp4"):
        if not ENABLE_AUDIO:
            raise ValueError(
                "Audio upload support is disabled (faster-whisper/ffmpeg not "
                "installed). Set ENABLE_AUDIO = True in backend.py once "
                "ffmpeg is installed to enable it."
            )
        return extract_text_from_audio(filepath)

    # Fallback: try reading as plain text
    try:
        with open(filepath, "r", encoding="utf-8", errors="ignore") as f:
            return f.read()
    except Exception:
        return ""


def add_document_to_store(filename: str, text: str):
    chunks = chunk_text(text)
    if not chunks:
        return 0

    ids, embeddings, documents, metadatas = [], [], [], []
    for i, chunk in enumerate(chunks):
        ids.append(f"{filename}-{uuid.uuid4().hex[:8]}-{i}")
        embeddings.append(embed_text(chunk))
        documents.append(chunk)
        metadatas.append({"source": filename, "chunk_index": i})

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )
    return len(chunks)


def retrieve_context(query: str, top_k=TOP_K):
    query_embedding = embed_text(query)
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
    )

    docs = results.get("documents", [[]])[0]
    metas = results.get("metadatas", [[]])[0]

    context_blocks = []
    sources = []
    for doc, meta in zip(docs, metas):
        src = meta.get("source", "unknown")
        sources.append(src)
        context_blocks.append(f"[Source: {src}]\n{doc}")

    return "\n\n---\n\n".join(context_blocks), sources


def build_rag_prompt(question: str, context: str) -> str:
    if not context.strip():
        return question

    return f"""You are a helpful assistant. Use the context below to answer the
question. If the answer isn't contained in the context, say so and answer
from general knowledge, making clear you're doing so.

Context:
{context}

Question: {question}

Answer:"""


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------
@app.route("/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file provided"}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"error": "Empty filename"}), 400

    filename = file.filename
    suffix = "." + filename.rsplit(".", 1)[-1] if "." in filename else ""

    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        file.save(tmp.name)
        tmp_path = tmp.name

    try:
        text = extract_text(tmp_path, filename)
        if not text.strip():
            return jsonify({"error": "Could not extract any text from file"}), 422

        num_chunks = add_document_to_store(filename, text)
        return jsonify({
            "message": f"Indexed '{filename}' successfully",
            "chunks_added": num_chunks,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500
    finally:
        os.remove(tmp_path)


@app.route("/documents", methods=["GET"])
def list_documents():
    """Return distinct source filenames currently indexed."""
    data = collection.get()
    sources = sorted({m.get("source", "unknown") for m in data.get("metadatas", [])})
    return jsonify({"documents": sources, "total_chunks": len(data.get("ids", []))})


@app.route("/documents/<filename>", methods=["DELETE"])
def delete_document(filename):
    collection.delete(where={"source": filename})
    return jsonify({"message": f"Deleted chunks for '{filename}'"})


@app.route("/models", methods=["GET"])
def list_models():
    """Return the list of models currently pulled in Ollama."""
    try:
        resp = requests.get(OLLAMA_TAGS_URL, timeout=10)
        resp.raise_for_status()
        data = resp.json()
        models = [m["name"] for m in data.get("models", [])]
        return jsonify({"models": models, "default": DEFAULT_CHAT_MODEL})
    except Exception as e:
        return jsonify({"error": str(e), "models": [], "default": DEFAULT_CHAT_MODEL}), 500


@app.route("/chat", methods=["POST"])
def chat():
    data = request.get_json()
    message = data.get("message", "")
    use_rag = data.get("use_rag", True)
    model = data.get("model") or DEFAULT_CHAT_MODEL

    if not message:
        return jsonify({"error": "No message provided"}), 400

    context, sources = ("", [])
    if use_rag:
        try:
            context, sources = retrieve_context(message)
        except Exception:
            # If retrieval fails (e.g. empty collection), fall back to plain chat
            context, sources = "", []

    prompt = build_rag_prompt(message, context)

    response = requests.post(
        OLLAMA_GENERATE_URL,
        json={
            "model": model,
            "prompt": prompt,
            "stream": False,
            "keep_alive": "30m",
            "options": {"num_predict": MAX_OUTPUT_TOKENS},
        },
        timeout=300,
    )
    response.raise_for_status()
    result = response.json()

    return jsonify({
        "response": result.get("response", "No response"),
        "sources": sorted(set(sources)),
        "model": model,
    })


if __name__ == "__main__":
    app.run(debug=True, port=5000)