# Windows Quick Setup Guide

## 1. Install Python
- Download from https://www.python.org/downloads/
- During install, **check "Add python.exe to PATH"**
- Verify: open a new terminal and run `python --version`

## 2. Install Ollama
- Download from https://ollama.com and install normally
- Verify: open a terminal and run `ollama --version`

## 3. Pull required models
Open a terminal and run:
```
ollama pull nomic-embed-text
ollama pull qwen2.5:1.5b
```

## 4. Download this project
Either:
- Click **Code → Download ZIP** on the GitHub repo page, then extract it
- Or clone: `git clone https://github.com/YOUR_USERNAME/fusion-ai-rag.git`

## 5. Install Python packages
Open a terminal inside the project folder:
```
python -m pip install -r requirements.txt
```

## 6. Run the backend
```
python backend.py
```
You should see: `Running on http://127.0.0.1:5000`

## 7. Open the app
Open `index.html` in Chrome, Edge, or Firefox.

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `python` not recognized | Reinstall Python and check "Add to PATH" |
| `pip` not recognized | Use `python -m pip install ...` instead |
| `No module named 'chromadb'` | Run `python -m pip install chromadb` |
| `No module named 'pypdf'` | Run `python -m pip install pypdf` |
| Model dropdown says "Backend not reachable" | Make sure `python backend.py` is running |
| Upload fails with "No module named..." | Run `python -m pip install -r requirements.txt` again |
