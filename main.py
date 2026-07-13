"""
Ask questions about your own documents (RAG: Retrieval-Augmented Generation).

Run 'python ingest.py' first to build the vector store, then:
Run with: python main.py
"""

import os
import sys

from dotenv import load_dotenv

DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"
EMBEDDING_MODEL = "all-MiniLM-L6-v2"
TOP_K = 8                      # how many chunks to retrieve per question
MODEL = "claude-sonnet-4-5"
MAX_TOKENS = 1024

SYSTEM_PROMPT = """You answer questions using ONLY the provided context from the user's documents.
If the answer isn't in the context, say so clearly instead of guessing.
Keep answers concise and cite which source file you used."""


def load_api_key() -> str:
    load_dotenv()
    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key.")
        sys.exit(1)
    return api_key


def load_collection():
    import chromadb

    if not os.path.isdir(DB_DIR):
        print(f"No vector store found at '{DB_DIR}/'. Run 'python ingest.py' first.")
        sys.exit(1)

    client = chromadb.PersistentClient(path=DB_DIR)
    try:
        return client.get_collection(COLLECTION_NAME)
    except Exception:
        print("Collection not found. Run 'python ingest.py' first.")
        sys.exit(1)


def retrieve(collection, embed_model, question: str, top_k: int = TOP_K):
    query_embedding = embed_model.encode([question]).tolist()
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)
    chunks = results["documents"][0]
    sources = [meta["source"] for meta in results["metadatas"][0]]
    return chunks, sources


def build_prompt(question: str, chunks: list[str], sources: list[str]) -> str:
    context_blocks = "\n\n".join(
        f"[Source: {source}]\n{chunk}" for chunk, source in zip(chunks, sources)
    )
    return f"Context from documents:\n\n{context_blocks}\n\nQuestion: {question}"


def main() -> None:
    try:
        from anthropic import Anthropic
        from sentence_transformers import SentenceTransformer
    except ImportError:
        print("Missing dependency. Install requirements first:")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    client = Anthropic(api_key=load_api_key())
    collection = load_collection()

    print(f"Loading embedding model '{EMBEDDING_MODEL}'...")
    embed_model = SentenceTransformer(EMBEDDING_MODEL)

    print("RAG Q&A ready. Type 'exit' or 'quit' to leave.\n")

    while True:
        try:
            question = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nBye!")
            break

        if not question:
            continue
        if question.lower() in {"exit", "quit"}:
            print("Bye!")
            break

        chunks, sources = retrieve(collection, embed_model, question)
        prompt = build_prompt(question, chunks, sources)

        try:
            response = client.messages.create(
                model=MODEL,
                max_tokens=MAX_TOKENS,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": prompt}],
            )
        except Exception as exc:
            print(f"Error calling the API: {exc}")
            continue

        answer = response.content[0].text
        unique_sources = sorted(set(sources))
        print(f"Assistant: {answer}")
        print(f"(Quellen: {', '.join(unique_sources)})\n")


if __name__ == "__main__":
    main()
