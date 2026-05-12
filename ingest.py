"""ingest.py — scrape IGN Crimson Desert wiki pages and build a local ChromaDB vector store.

Uses qwen3-embedding:0.6b via Ollama for embeddings (runs fully locally).

Run once:
    python ingest.py

This creates a db/ folder in the current directory.
"""

from __future__ import annotations

import os
import time
from pathlib import Path
from typing import List

import requests
from bs4 import BeautifulSoup
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import OllamaEmbeddings

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SOURCES_FILE = Path("data/sources.txt")
DB_DIR = Path("db")
EMBEDDING_MODEL = "qwen3-embedding:0.6b"  # Pulled locally via Ollama
CHUNK_SIZE = 600       # Characters per chunk
CHUNK_OVERLAP = 80     # Overlap so context isn't lost at boundaries

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/124.0.0.0 Safari/537.36"
    )
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_urls(path: Path) -> List[str]:
    """Read one URL per line from the sources file, skipping blank lines and comments."""
    urls: List[str] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line and not line.startswith("#"):
                urls.append(line)
    return urls


def scrape_url(url: str) -> str:
    """Fetch a URL and extract the main readable text using BeautifulSoup."""
    print(f"  Fetching: {url}")
    try:
        resp = requests.get(url, headers=HEADERS, timeout=15)
        resp.raise_for_status()
    except requests.RequestException as exc:
        print(f"  ⚠️  Could not fetch {url}: {exc}")
        return ""

    soup = BeautifulSoup(resp.text, "html.parser")

    # Remove nav, ads, scripts, and other non-content elements
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "iframe"]):
        tag.decompose()

    # IGN wiki article body is usually inside <article> or the main content div
    article = soup.find("article") or soup.find("main") or soup.find("body")
    text = article.get_text(separator="\n", strip=True) if article else ""
    return text


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    print("=== Crimson Desert RAG — Ingest ===")
    print(f"Embedding model : {EMBEDDING_MODEL} (via Ollama)")
    print("Make sure the Ollama app is running before continuing.\n")

    # 1. Read source URLs
    if not SOURCES_FILE.exists():
        raise FileNotFoundError(f"Sources file not found: {SOURCES_FILE}")
    urls = load_urls(SOURCES_FILE)
    print(f"Found {len(urls)} source URL(s) in {SOURCES_FILE}")

    # 2. Scrape each URL
    raw_docs: List[str] = []
    for url in urls:
        text = scrape_url(url)
        if text:
            raw_docs.append(text)
        time.sleep(1)  # Be polite — don't hammer the server

    if not raw_docs:
        print("\n❌ No content was fetched. Check your internet connection and sources.txt.")
        return

    print(f"\nScraped {len(raw_docs)} page(s). Splitting into chunks...")

    # 3. Split text into chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " "],
    )
    all_chunks: List[str] = []
    for doc_text in raw_docs:
        all_chunks.extend(splitter.split_text(doc_text))

    print(f"Created {len(all_chunks)} chunk(s).")

    # 4. Build vector store using Ollama embeddings
    print(f"\nConnecting to Ollama for embeddings ('{EMBEDDING_MODEL}')...")
    embeddings = OllamaEmbeddings(model=EMBEDDING_MODEL)

    print(f"Building vector store in '{DB_DIR}'...")
    DB_DIR.mkdir(exist_ok=True)
    vectorstore = Chroma.from_texts(
        texts=all_chunks,
        embedding=embeddings,
        persist_directory=str(DB_DIR),
    )
    vectorstore.persist()

    print(f"\n✅ Done! Vector store saved to '{DB_DIR}'.")
    print("You can now run: python rag.py")


if __name__ == "__main__":
    main()
