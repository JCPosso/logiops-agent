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


def _chunk_by_section(text: str) -> list[str]:
    """Split markdown text into one chunk per '## ' section, each prefixed with
    the document's top-level '# ' title for context.

    Fixed-size windowing can split a single carrier/category's info across a
    chunk boundary, or merge the tail of one section with the head of the
    next — letting the LLM mix facts between them at synthesis time (e.g.
    attributing carrier A's SLA protocol to carrier B). Splitting on section
    headers instead keeps each chunk to exactly one topic.

    Falls back to `_chunk_text` for documents with no '## ' headers at all.
    """
    lines = text.split("\n")
    title_lines: list[str] = []
    sections: list[list[str]] = []
    current_section: list[str] | None = None

    for line in lines:
        if line.startswith("## "):
            if current_section is not None:
                sections.append(current_section)
            current_section = [line]
        elif current_section is not None:
            current_section.append(line)
        else:
            title_lines.append(line)
    if current_section is not None:
        sections.append(current_section)

    if not sections:
        return _chunk_text(text)

    title = "\n".join(title_lines).strip()
    chunks = []
    for section in sections:
        section_text = "\n".join(section).strip()
        chunks.append(f"{title}\n\n{section_text}")
    return chunks


def _extract_section_heading(chunk: str) -> str:
    """Return the text of a chunk's '## ' section heading, or '' if it has none."""
    for line in chunk.split("\n"):
        if line.startswith("## "):
            return line[3:].strip()
    return ""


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
            for i, chunk in enumerate(_chunk_by_section(text)):
                ids.append(f"{source}-{i}")
                documents.append(chunk)
                metadatas.append({"source": source, "section": _extract_section_heading(chunk)})

        if documents:
            self._collection.upsert(ids=ids, documents=documents, metadatas=metadatas)
        return len(documents)

    def query(self, question: str, k: int = 3) -> list[RagResult]:
        """Return the k most relevant document chunks for question, ranked by
        similarity score, plus any chunk whose section heading is explicitly
        named in the question.

        On a small corpus with several structurally-similar sections (e.g.
        five carriers described in near-identical terms), dense retrieval
        alone can rank a specific named entity just outside top-k — silently
        dropping it from a "compare X and Y" question — or rank it inside
        top-k but with a noticeably lower score than the best match, which a
        downstream relevance-margin filter (comparing each score against the
        single best one) can then drop just the same. An exact name match is
        stronger evidence of relevance than embedding similarity alone, so
        ANY chunk whose section is named in the question — whether inside or
        outside the natural top-k — has its score boosted to the top result's
        score (judged at least as relevant, not less, than the best semantic
        match) rather than its own, possibly lower, semantic score.
        """
        total = self._collection.count()
        if total == 0:
            return []
        n_results = min(total, max(k, 20))
        results = self._collection.query(query_texts=[question], n_results=n_results)

        question_lower = question.lower()
        ranked = []
        for text, metadata, distance in zip(
            results["documents"][0], results["metadatas"][0], results["distances"][0]
        ):
            ranked.append(
                (RagResult(text=text, source=metadata["source"], score=1 - distance), metadata.get("section", ""))
            )

        if not ranked:
            return []
        top_score = ranked[0][0].score

        def _boost_if_named(result: RagResult, section: str) -> RagResult:
            if section and section.lower() in question_lower:
                return RagResult(text=result.text, source=result.source, score=top_score)
            return result

        top_k = [_boost_if_named(result, section) for result, section in ranked[:k]]
        keyword_matches = [
            _boost_if_named(result, section)
            for result, section in ranked[k:]
            if section and section.lower() in question_lower
        ]

        return top_k + keyword_matches
