"""rag.py — interactive Crimson Desert Q&A powered by a local Ollama model + ChromaDB.

Make sure you have:
  1. Ollama running (open the Ollama app from your Start Menu)
  2. A model pulled:  ollama pull mistral
  3. The vector DB built:  python ingest.py

Then run:
    python rag.py
"""

from __future__ import annotations

from pathlib import Path

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import Ollama
from langchain.chains import RetrievalQA
from langchain.prompts import PromptTemplate

# ---------------------------------------------------------------------------
# Configuration — change MODEL_NAME to any model you've pulled
# ---------------------------------------------------------------------------

MODEL_NAME: str = "mistral"   # Try: "phi3", "llama3", "gemma2:2b" for less RAM
DB_DIR: Path = Path("db")
EMBEDDING_MODEL: str = "all-MiniLM-L6-v2"   # Must match what ingest.py used
TOP_K: int = 4   # How many wiki chunks to retrieve per question

# ---------------------------------------------------------------------------
# Prompt template
# ---------------------------------------------------------------------------

PROMPT_TEMPLATE = """
You are a helpful Crimson Desert game guide assistant.
Use ONLY the context below (from the official IGN wiki) to answer the question.
If the context doesn't contain enough information, say so honestly.

Context:
{context}

Question: {question}

Answer:"""

prompt = PromptTemplate(
    input_variables=["context", "question"],
    template=PROMPT_TEMPLATE,
)


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------

def build_chain() -> RetrievalQA:
    """Load the vector store, LLM, and assemble the RAG chain."""
    if not DB_DIR.exists():
        raise FileNotFoundError(
            f"Vector store not found at '{DB_DIR}'.\n"
            "Please run: python ingest.py"
        )

    print(f"Loading embeddings model '{EMBEDDING_MODEL}'...")
    embeddings = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)

    print(f"Loading vector store from '{DB_DIR}'...")
    vectorstore = Chroma(
        persist_directory=str(DB_DIR),
        embedding_function=embeddings,
    )
    retriever = vectorstore.as_retriever(search_kwargs={"k": TOP_K})

    print(f"Connecting to Ollama model '{MODEL_NAME}'...")
    print("(Make sure the Ollama app is running on your PC)\n")
    llm = Ollama(model=MODEL_NAME, temperature=0.1)

    chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=False,
    )
    return chain


# ---------------------------------------------------------------------------
# Interactive loop
# ---------------------------------------------------------------------------

def main() -> None:
    print("=" * 50)
    print("  🗡️  Crimson Desert RAG Assistant")
    print(f"  Model: {MODEL_NAME}")
    print("  Type your question and press Enter.")
    print("  Type 'exit' to quit.")
    print("=" * 50)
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
            result = chain.invoke({"query": question})
            answer = result.get("result", "").strip()
            print(answer)
        except Exception as exc:
            print(f"\n⚠️  Error: {exc}")
            print("Is Ollama running? Try opening the Ollama app from the Start Menu.")

        print()


if __name__ == "__main__":
    main()
