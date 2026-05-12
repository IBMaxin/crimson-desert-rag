"""rag.py — interactive Crimson Desert Q&A powered by Ollama + ChromaDB.

Make sure you have:
  1. Ollama running (open the Ollama app from your Start Menu)
  2. Models already pulled:
       ollama pull qwen3.5:4b
       ollama pull qwen3-embedding:0.6b
  3. Vector DB built:  python ingest.py

Then run:
    python rag.py
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List

# Suppress ChromaDB telemetry noise
os.environ["ANONYMIZED_TELEMETRY"] = "False"
os.environ["CHROMA_TELEMETRY"] = "False"

import ollama
from langchain_chroma import Chroma
from langchain_core.embeddings import Embeddings
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnablePassthrough
from langchain_ollama import OllamaLLM

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

LLM_MODEL: str = "qwen3.5:4b"
EMBEDDING_MODEL: str = "qwen3-embedding:0.6b"  # Must match ingest.py
DB_DIR: Path = Path("db")
TOP_K: int = 4
OLLAMA_HOST: str = "http://localhost:11434"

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
# Prompt
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """You are a helpful Crimson Desert game guide assistant.
Use ONLY the context below (from the official IGN wiki) to answer the question.
If the context doesn't contain enough information, say so honestly.

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate.from_template(PROMPT_TEMPLATE)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def format_docs(docs) -> str:  # type: ignore[no-untyped-def]
    return "\n\n".join(doc.page_content for doc in docs)


def build_chain():  # type: ignore[return]
    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Vector store not found at '{DB_DIR}'.\n"
            "Please run: python ingest.py"
        )

    print(f"Loading embeddings ('{EMBEDDING_MODEL}')...")
    embeddings = OllamaDirectEmbeddings(model=EMBEDDING_MODEL)

    print(f"Loading vector store from '{DB_DIR}'...")
    vectorstore = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    print(f"Connecting to Ollama LLM ('{LLM_MODEL}')...")
    print("(Make sure the Ollama app is running on your PC)\n")
    llm = OllamaLLM(model=LLM_MODEL, base_url=OLLAMA_HOST, temperature=0.1)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 52)
    print("  🗡️  Crimson Desert RAG Assistant")
    print(f"  LLM      : {LLM_MODEL}")
    print(f"  Embeddings: {EMBEDDING_MODEL}")
    print(f"  Ollama   : {OLLAMA_HOST}")
    print("  Type your question and press Enter.")
    print("  Type 'exit' to quit.")
    print("=" * 52)
    print()

    chain = build_chain()
    print("✅ Ready! Ask me anything about Crimson Desert.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGoodbye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit", "q"}:
            print("Goodbye!")
            break

        print("\nAssistant: ", end="", flush=True)
        try:
            answer = chain.invoke(question)
            print(answer.strip())
        except Exception as exc:
            print(f"\n⚠️  Error: {exc}")
            print("Is Ollama running? Try opening the Ollama app from the Start Menu.")

        print()


if __name__ == "__main__":
    main()
