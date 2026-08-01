import logging
from typing import Any

import chromadb

logger = logging.getLogger(__name__)

_client: chromadb.ClientAPI | None = None
_collection: Any = None


def init_store(persist_dir: str):
    """Initialize ChromaDB persistent client"""
    global _client, _collection
    logger.info(f"Initializing ChromaDB at {persist_dir}")
    _client = chromadb.PersistentClient(path=persist_dir)
    _collection = _client.get_or_create_collection(
        name="documents",
        metadata={"hnsw:space": "cosine"},
    )


def get_collection():
    """Get the ChromaDB collection"""
    if _collection is None:
        raise RuntimeError("Vector store not initialized. Call init_store() first.")
    return _collection


def add_documents(
    doc_id: str,
    chunks: list[dict],
    embeddings: list[list[float]],
):
    """Add document chunks to vector store"""
    collection = get_collection()

    ids = [f"{doc_id}_{i}" for i in range(len(chunks))]
    documents = [c["text"] for c in chunks]
    metadatas = [
        {
            "doc_id": doc_id,
            "source": c["metadata"].get("source", ""),
            "chunk_index": c["metadata"].get("chunk_index", i),
        }
        for i, c in enumerate(chunks)
    ]

    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas,
    )

    logger.info(f"Added {len(chunks)} chunks for document {doc_id}")


def search(query_embedding: list[float], top_k: int = 5) -> list[dict]:
    """Search for similar documents"""
    collection = get_collection()

    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k,
        include=["documents", "metadatas", "distances"],
    )

    formatted = []
    if results["ids"] and results["ids"][0]:
        for i in range(len(results["ids"][0])):
            distance = results["distances"][0][i]
            formatted.append(
                {
                    "id": results["ids"][0][i],
                    "text": results["documents"][0][i],
                    "metadata": results["metadatas"][0][i],
                    "score": 1 - distance,
                }
            )

    return formatted


def delete_document(doc_id: str) -> int:
    """Delete all chunks for a document. Returns number of chunks removed."""
    collection = get_collection()

    results = collection.get(where={"doc_id": doc_id})
    chunk_count = len(results["ids"])

    if chunk_count > 0:
        collection.delete(ids=results["ids"])
        logger.info(f"Deleted {chunk_count} chunks for document {doc_id}")

    return chunk_count


def list_documents() -> list[dict]:
    """List all unique documents in the store"""
    collection = get_collection()
    results = collection.get(include=["metadatas"])

    docs = {}
    for metadata in results["metadatas"]:
        doc_id = metadata["doc_id"]
        if doc_id not in docs:
            docs[doc_id] = {
                "doc_id": doc_id,
                "source": metadata.get("source", ""),
                "chunks": 0,
            }
        docs[doc_id]["chunks"] += 1

    return list(docs.values())


def get_store_stats() -> dict:
    """Get vector store statistics"""
    collection = get_collection()
    count = collection.count()
    return {"total_chunks": count, "status": "connected"}
