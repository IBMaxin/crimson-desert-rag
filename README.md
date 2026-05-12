# 🗡️ Crimson Desert RAG

A **local** Retrieval-Augmented Generation (RAG) assistant for **Crimson Desert**, running 100% on your Windows 11 PC via [Ollama](https://ollama.com/).

| Component | Model |
|---|---|
| 🤖 Chat / Answer LLM | `qwen3.5:4b` (3.4 GB) |
| 🔍 Embeddings | `qwen3-embedding:0.6b` (639 MB) |

Ask questions like:
- *"What weapons should I grab early?"*
- *"What should I do first in Crimson Desert?"*
- *"Give me walkthrough tips for the early chapters."*

---

## 🖥️ Requirements

| Requirement | Notes |
|---|---|
| Windows 11 | 64-bit |
| Python 3.10+ | [python.org](https://www.python.org/downloads/) |
| Ollama | [ollama.com](https://ollama.com/) — install & run |
| RAM | 8 GB minimum — both models fit comfortably in 8 GB |

> ✅ **RAM note:** `qwen3.5:4b` (3.4 GB) + `qwen3-embedding:0.6b` (639 MB) together use ~4–5 GB of RAM, so **8 GB is plenty**.

---

## ⚡ Quick Start

### Step 1 — Make sure Ollama is running and models are pulled

```powershell
# You should already have these — verify with:
ollama list

# If missing, pull them:
ollama pull qwen3.5:4b
ollama pull qwen3-embedding:0.6b
```

### Step 2 — Clone this repo

```powershell
git clone https://github.com/IBMaxin/crimson-desert-rag.git
cd crimson-desert-rag
```

### Step 3 — Install Python dependencies

```powershell
pip install -r requirements.txt
```

### Step 4 — Ingest the wiki data (run once)

This scrapes the IGN Crimson Desert wiki pages and builds a local vector database:

```powershell
python ingest.py
```

This creates a `db/` folder. You only need to run this once (or again if the wiki updates).

### Step 5 — Ask questions!

```powershell
python rag.py
```

Type your question and press Enter. Type `exit` to quit.

---

## 📁 Project Structure

```
crimson-desert-rag/
├── ingest.py          # Scrapes wiki & builds vector DB
├── rag.py             # Interactive Q&A loop
├── requirements.txt   # Python dependencies
├── data/
│   └── sources.txt    # List of IGN wiki URLs to ingest
└── db/                # Created after running ingest.py (ChromaDB)
```

---

## 🔧 Changing the Models

Open `rag.py` and find these lines near the top:

```python
LLM_MODEL: str = "qwen3.5:4b"
EMBEDDING_MODEL: str = "qwen3-embedding:0.6b"
```

If you change `EMBEDDING_MODEL`, you **must** also update the same variable in `ingest.py` and re-run `python ingest.py` to rebuild the `db/` folder with the new embeddings.

---

## 📚 Data Sources

- [IGN Walkthrough](https://www.ign.com/wikis/crimson-desert/Walkthrough)
- [Best Early Weapons](https://www.ign.com/wikis/crimson-desert/Best_Early_Weapons)
- [Essential Tips and Tricks](https://www.ign.com/wikis/crimson-desert/Essential_Tips_and_Tricks)
- [Things to Do First](https://www.ign.com/wikis/crimson-desert/Things_to_Do_First_in_Crimson_Desert)

---

## 🛠️ Troubleshooting

| Problem | Fix |
|---|---|
| `ollama: command not found` | Install Ollama from [ollama.com](https://ollama.com) and open the app |
| `Connection refused` | Open Ollama from the Start Menu first, then run the scripts |
| `model not found` | Run `ollama pull qwen3.5:4b` and `ollama pull qwen3-embedding:0.6b` |
| Empty answers | Re-run `ingest.py` — the wiki pages may have been inaccessible |
| Wrong answers after switching models | Delete `db/` and re-run `ingest.py` to rebuild embeddings |
