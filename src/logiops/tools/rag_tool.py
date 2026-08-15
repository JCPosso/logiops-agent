from __future__ import annotations

import glob
import os
from dataclasses import dataclass

import chromadb
from chromadb.utils import embedding_functions

DOCS_DIR = os.path.join(os.path.dirname(__file__), "..", "documents", "seed_docs")
COLLECTION_NAME = "logiops_docs"


def _chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> list[str]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")
    chunks = []
    start = 0
    while start < len(text):
        end = start + chunk_size
        chunks.append(text[start:end])
        start = end - overlap
    return chunks


@dataclass
class RagResult:
    text: str
    source: str
    score: float


class RagTool:
    def __init__(self, persist_dir: str, embedding_model: str = "all-MiniLM-L6-v2"):
        """Open (or create) a persistent Chroma-backed vector store for RAG document retrieval."""
        self._client = chromadb.PersistentClient(path=persist_dir)
        self._embedder = embedding_functions.SentenceTransformerEmbeddingFunction(
            model_name=embedding_model
        )
        self._collection = self._client.get_or_create_collection(
            name=COLLECTION_NAME, embedding_function=self._embedder
        )

    def ingest_directory(self, docs_dir: str = DOCS_DIR) -> int:
        """Ingest all markdown documents in docs_dir into the vector store, returning the number of chunks indexed."""
        ids, documents, metadatas = [], [], []
        for path in sorted(glob.glob(os.path.join(docs_dir, "*.md"))):
            source = os.path.basename(path)
            with open(path, encoding="utf-8") as f:
                text = f.read()
            for i, chunk in enumerate(_chunk_text(text)):
                ids.append(f"{source}-{i}")
                documents.append(chunk)
                metadatas.append({"source": source})

        if documents:
            self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(documents)

    def query(self, question: str, k: int = 3) -> list[RagResult]:
        """Return the k most relevant document chunks for question, ranked by similarity score."""
        results = self._collection.query(query_texts=[question], n_results=k)
        output = []
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            output.append(RagResult(text=text, source=metadata["source"], score=1 - distance))
        return output
