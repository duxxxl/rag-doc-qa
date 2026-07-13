"""
Ingest documents from the docs/ folder into a local Chroma vector store.

Run with: python ingest.py
Reads .txt and .pdf files from docs/, splits them into overlapping chunks,
embeds each chunk locally (sentence-transformers), and stores everything
in a persistent Chroma collection under ./chroma_db.
"""

import os
import sys

DOCS_DIR = "docs"
DB_DIR = "chroma_db"
COLLECTION_NAME = "documents"
CHUNK_SIZE = 800       # characters per chunk
CHUNK_OVERLAP = 150    # overlap between consecutive chunks, so context isn't cut off
EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small, fast, runs locally, no API key needed


def read_txt(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_pdf(path: str) -> str:
    from pypdf import PdfReader

    reader = PdfReader(path)
    return "\n".join(page.extract_text() or "" for page in reader.pages)


def load_documents(docs_dir: str) -> list[tuple[str, str]]:
    """Returns a list of (filename, full_text) tuples."""
    documents = []
    for filename in sorted(os.listdir(docs_dir)):
        path = os.path.join(docs_dir, filename)
        if filename.lower().endswith(".txt"):
            documents.append((filename, read_txt(path)))
        elif filename.lower().endswith(".pdf"):
            documents.append((filename, read_pdf(path)))
    return documents


def chunk_text(text: str, chunk_size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> list[str]:
    """Splits text into overlapping chunks so no sentence gets cut off between two chunks."""
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunk = text[start:end].strip()
        if chunk:
            chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


def get_or_create_collection(client, name: str):
    existing = [c.name for c in client.list_collections()]
    if name in existing:
        client.delete_collection(name)
    return client.create_collection(name)


def main() -> None:
    if not os.path.isdir(DOCS_DIR):
        print(f"'{DOCS_DIR}/' does not exist. Create it and add .txt or .pdf files.")
        sys.exit(1)

    documents = load_documents(DOCS_DIR)
    if not documents:
        print(f"No .txt or .pdf files found in '{DOCS_DIR}/'. Add some and rerun.")
        sys.exit(1)

    print(f"Found {len(documents)} document(s). Chunking...")

    all_chunks = []
    all_ids = []
    all_metadatas = []
    for filename, text in documents:
        chunks = chunk_text(text)
        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk)
            all_ids.append(f"{filename}::chunk-{i}")
            all_metadatas.append({"source": filename, "chunk_index": i})
        print(f"  {filename}: {len(chunks)} chunk(s)")

    print(f"\nTotal chunks: {len(all_chunks)}")
    print(f"Loading embedding model '{EMBEDDING_MODEL}' (first run downloads it, ~90MB)...")

    try:
        from sentence_transformers import SentenceTransformer
        import chromadb
    except ImportError:
        print("Missing dependency. Install requirements first:")
        print("  pip install -r requirements.txt")
        sys.exit(1)

    model = SentenceTransformer(EMBEDDING_MODEL)
    print("Embedding chunks...")
    embeddings = model.encode(all_chunks, show_progress_bar=True).tolist()

    client = chromadb.PersistentClient(path=DB_DIR)
    collection = get_or_create_collection(client, COLLECTION_NAME)

    collection.add(
        ids=all_ids,
        embeddings=embeddings,
        documents=all_chunks,
        metadatas=all_metadatas,
    )

    print(f"\nDone. {len(all_chunks)} chunks stored in '{DB_DIR}/'. Run 'python main.py' to ask questions.")


if __name__ == "__main__":
    main()
