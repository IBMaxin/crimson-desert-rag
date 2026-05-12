"""ingest.py — scrape IGN Crimson Desert wiki pages and build a local ChromaDB vector store.

Uses qwen3-embedding:0.6b via Ollama for embeddings (runs fully locally).

Run once (or re-run if wiki content changes):
    python ingest.py
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List

# Suppress ChromaDB telemetry noise
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

import ollama
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SOURCES_FILE = Path("data/sources.txt")
DB_DIR = Path("db")
EMBEDDING_MODEL = "qwen3-embedding:0.6b"
CHUNK_SIZE = 600
CHUNK_OVERLAP = 80
OLLAMA_HOST = "http://localhost:11434"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Custom embeddings class (uses ollama library directly for reliability)
# ---------------------------------------------------------------------------

class OllamaDirectEmbeddings(Embeddings):
    """Thin wrapper around the ollama Python library for embeddings."""

    def __init__(self, model: str) -> None:
        self.model = model
        self._client = ollama.Client(host=OLLAMA_HOST)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        result = self._client.embed(model=self.model, input=texts)
        return result.embeddings

    def embed_query(self, text: str) -> List[float]:
        result = self._client.embed(model=self.model, input=[text])
        return result.embeddings[0]


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_urls(path: Path) -> List[str]:
    urls: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def scrape_url(url: str) -> str:
    print(f"  Fetching: {url}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  ⚠️  Could not fetch {url}: {exc}")
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "iframe"]):
        tag.decompose()

    article = soup.find("article") or soup.find("main") or soup.find("body")
    return article.get_text(separator="\n", strip=True) if article else ""


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Crimson Desert RAG — Ingest ===")
    print(f"Embedding model : {EMBEDDING_MODEL} (via Ollama)")
    print(f"Ollama host     : {OLLAMA_HOST}")
    print("Make sure the Ollama app is running before continuing.\n")

    if not SOURCES_FILE.exists():
        raise FileNotFoundError(f"Sources file not found: {SOURCES_FILE}")

    urls = load_urls(SOURCES_FILE)
    print(f"Found {len(urls)} source URL(s) in {SOURCES_FILE}")

    raw_docs: List[str] = []
    for url in urls:
        text = scrape_url(url)
        if text:
            raw_docs.append(text)
        time.sleep(1)

    if not raw_docs:
        print("\n❌ No content fetched. Check your internet connection and sources.txt.")
        return

    print(f"\nScraped {len(raw_docs)} page(s). Splitting into chunks...")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    all_chunks: List[str] = []
    for doc_text in raw_docs:
        all_chunks.extend(splitter.split_text(doc_text))

    print(f"Created {len(all_chunks)} chunk(s).")
    print(f"\nConnecting to Ollama for embeddings ('{EMBEDDING_MODEL}')...")

    embeddings = OllamaDirectEmbeddings(model=EMBEDDING_MODEL)

    try:
        embeddings.embed_query("test")
        print("✅ Ollama connection confirmed.")
    except Exception as exc:
        print(f"\n❌ Cannot reach Ollama: {exc}")
        print(f"Please make sure Ollama is running at {OLLAMA_HOST}")
        return

    print(f"Building vector store in '{DB_DIR}'...")
    DB_DIR.mkdir(exist_ok=True)

    Chroma.from_texts(
        texts=all_chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )

    print(f"\n✅ Done! Vector store saved to '{DB_DIR}'.")
    print("You can now run: python rag.py")


if __name__ == "__main__":
    main()
