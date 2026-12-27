"""Chroma vector database, one collection per embedding model (dimensions never mix)."""
import re
from dataclasses import dataclass

import chromadb
from chromadb.config import Settings

from .chunker import Chunk


@dataclass(frozen=True)
class Hit:
    chunk: Chunk
    score: float  # cosine similarity, higher is closer


class VectorStore:
    def __init__(self, path: str, embedder):
        self.embedder = embedder
        self.client = chromadb.PersistentClient(path=path, settings=Settings(anonymized_telemetry=False))
        self.name = re.sub(r"[^a-zA-Z0-9_-]", "-", f"docs-{embedder.name}")

    def _collection(self, name: str | None = None):
        # embedding_function=None: we always pass vectors, so Chroma never downloads its own model.
        return self.client.get_or_create_collection(
            name or self.name, embedding_function=None, configuration={"hnsw": {"space": "cosine"}}
        )

    def _drop(self, name: str) -> None:
        if any(c.name == name for c in self.client.list_collections()):
            self.client.delete_collection(name)

    def rebuild(self, chunks: list[Chunk]) -> int:
        """Re-index from scratch. The old index is replaced only once the new one is complete."""
        if not chunks:
            raise ValueError("no text found in the documents")
        vectors = self.embedder.embed_documents([c.embedding_text for c in chunks])
        staging = f"{self.name}-new"
        self._drop(staging)
        collection = self._collection(staging)
        collection.add(
            ids=[c.id for c in chunks],
            embeddings=vectors,
            documents=[c.text for c in chunks],
            metadatas=[{"source": c.source, "title": c.title, "section": c.section} for c in chunks],
        )
        self._drop(self.name)
        collection.modify(name=self.name)
        return len(chunks)

    def count(self) -> int:
        return self._collection().count()

    def search(self, query: str, k: int = 4) -> list[Hit]:
        collection = self._collection()
        total = collection.count()
        if total == 0:
            raise RuntimeError("index is empty: run `python -m rag ingest` first")
        result = collection.query(
            query_embeddings=[self.embedder.embed_query(query)],
            n_results=min(k, total),
            include=["documents", "metadatas", "distances"],
        )
        return [
            Hit(Chunk(id=i, text=d, **m), round(1 - dist, 4))
            for i, d, m, dist in zip(
                result["ids"][0], result["documents"][0], result["metadatas"][0], result["distances"][0]
            )
        ]
