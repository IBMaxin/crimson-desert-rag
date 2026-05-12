# 🗡️ Crimson Desert RAG

A **local** Retrieval-Augmented Generation (RAG) assistant for the game **Crimson Desert**, running 100% on your Windows 11 PC via [Ollama](https://ollama.com/).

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
| RAM | 8 GB minimum; **16 GB recommended** for `mistral` or `llama3` |

> ⚠️ **RAM note:** Local LLMs are memory-hungry. With 8 GB RAM, use `phi3` or `gemma2:2b` (smaller/faster). With 16 GB+, `mistral` or `llama3` will give much better answers.

---

## ⚡ Quick Start

### Step 1 — Install Ollama and pull a model

```powershell
# After installing Ollama from https://ollama.com/
ollama pull mistral        # 16 GB RAM+
# OR
ollama pull phi3           # 8 GB RAM (lighter)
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

### Step 4 — Ingest the wiki data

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

## 🔧 Changing the Model

Open `rag.py` and find this line near the top:

```python
MODEL_NAME = "mistral"  # Change to "phi3", "llama3", etc.
```

Change it to any model you've pulled with `ollama pull <model>`.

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
| `ollama: command not found` | Make sure Ollama is installed and the app is running |
| `Connection refused` | Open Ollama from the Start Menu first, then run the scripts |
| Out of memory / crash | Switch to a smaller model (`phi3` or `gemma2:2b`) |
| Empty answers | Re-run `ingest.py` — the wiki pages may have been inaccessible |
