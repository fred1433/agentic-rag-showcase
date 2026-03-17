"""Vector retriever backed by ChromaDB with automatic embedding."""

from functools import lru_cache

import chromadb
from chromadb.config import Settings

import config


@lru_cache(maxsize=1)
def _get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(
        path=config.CHROMA_PERSIST_DIR,
        settings=Settings(anonymized_telemetry=False),
    )


def _get_collection(client: chromadb.ClientAPI | None = None):
    client = client or _get_client()
    return client.get_or_create_collection(
        name=config.COLLECTION_NAME,
        metadata={"hnsw:space": "cosine"},
    )


class VectorRetriever:
    """Thin wrapper around ChromaDB for semantic search and document ingestion."""

    def __init__(self, collection_name: str | None = None, persist_dir: str | None = None):
        settings = Settings(anonymized_telemetry=False)
        self._client = chromadb.PersistentClient(
            path=persist_dir or config.CHROMA_PERSIST_DIR,
            settings=settings,
        )
        self._collection = self._client.get_or_create_collection(
            name=collection_name or config.COLLECTION_NAME,
            metadata={"hnsw:space": "cosine"},
        )

    def search(self, query: str, top_k: int = 5) -> list[dict]:
        """Semantic search. Returns list of {id, text, metadata, distance}."""
        if self._collection.count() == 0:
            return []
        results = self._collection.query(
            query_texts=[query],
            n_results=min(top_k, self._collection.count()),
        )
        return [
            {
                "id": results["ids"][0][i],
                "text": results["documents"][0][i],
                "metadata": results["metadatas"][0][i] if results["metadatas"] else {},
                "distance": results["distances"][0][i] if results["distances"] else None,
            }
            for i in range(len(results["ids"][0]))
        ]

    def add_documents(self, documents: list[dict]) -> int:
        """Add documents. Each dict needs 'id', 'text', optional 'metadata'."""
        ids = [d["id"] for d in documents]
        texts = [d["text"] for d in documents]
        metadatas = [d.get("metadata", {}) for d in documents]
        self._collection.add(documents=texts, ids=ids, metadatas=metadatas)
        return len(ids)

    def stats(self) -> dict:
        return {"collection": self._collection.name, "document_count": self._collection.count()}


# Module-level functions for backward compat (used by ingest.py CLI)
def search(query: str, top_k: int = config.TOP_K_RESULTS) -> list[dict]:
    return _default_retriever().search(query, top_k)


def add_documents(documents: list[dict]) -> int:
    return _default_retriever().add_documents(documents)


def collection_stats() -> dict:
    return _default_retriever().stats()


@lru_cache(maxsize=1)
def _default_retriever() -> VectorRetriever:
    return VectorRetriever()
