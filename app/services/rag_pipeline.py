import logging
from pathlib import Path

from app.config import get_settings
from app.models.schemas import ChatResponse, DocumentUploadResponse, Source
from app.services import document_processor, embeddings, llm_service, vector_store

logger = logging.getLogger(__name__)

UPLOAD_DIR = Path("uploads")


def _save_file(file_content: bytes, filename: str, doc_id: str) -> Path:
    """Save uploaded file to disk"""
    UPLOAD_DIR.mkdir(parents=True, exist_ok=True)
    suffix = Path(filename).suffix
    saved_path = UPLOAD_DIR / f"{doc_id}{suffix}"
    saved_path.write_bytes(file_content)
    logger.info(f"File saved to {saved_path}")
    return saved_path


async def process_upload(file_content: bytes, filename: str) -> DocumentUploadResponse:
    """Process and index a document"""
    settings = get_settings()

    max_size_bytes = settings.max_upload_size_mb * 1024 * 1024
    if len(file_content) > max_size_bytes:
        raise ValueError(f"File exceeds maximum size of {settings.max_upload_size_mb}MB")

    suffix = Path(filename).suffix.lower()
    if suffix not in (".pdf", ".txt"):
        raise ValueError(f"Unsupported file type: {suffix}. Only PDF and TXT are supported.")

    doc_id = document_processor.generate_doc_id(filename)

    _save_file(file_content, filename, doc_id)

    text, file_type = document_processor.parse_document(file_content, filename)
    if not text.strip():
        raise ValueError("Document contains no readable text")

    chunks = document_processor.chunk_text(
        text,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        source_filename=filename,
    )
    if not chunks:
        raise ValueError("Document could not be chunked")

    chunk_embeddings = await embeddings.get_embeddings(
        [c["text"] for c in chunks], settings
    )

    vector_store.add_documents(doc_id, chunks, chunk_embeddings)

    return DocumentUploadResponse(
        doc_id=doc_id,
        filename=filename,
        chunks=len(chunks),
        status="indexed",
    )


async def ask_question(
    question: str, provider: str | None = None
) -> ChatResponse:
    """Answer a question using RAG"""
    settings = get_settings()

    logger.info("=" * 60)
    logger.info(f"[RAG] NUEVA PREGUNTA: {question}")
    logger.info("-" * 60)

    query_embedding = await embeddings.get_query_embedding(question, settings)

    retrieved = vector_store.search(query_embedding, top_k=settings.retrieval_top_k)
    if not retrieved:
        logger.info("[RAG] CONTEXT: Sin documentos encontrados en el indice")
        logger.info("=" * 60)
        return ChatResponse(
            answer="No documents found in the index. Please upload some documents first.",
            sources=[],
            provider_used="none",
        )

    logger.info(f"[RAG] CONTEXT: {len(retrieved)} chunks recuperados")
    logger.info("-" * 60)
    for i, chunk in enumerate(retrieved, 1):
        source = chunk["metadata"].get("source", "unknown")
        chunk_idx = chunk["metadata"].get("chunk_index", "?")
        score = chunk.get("score", 0)
        logger.info(f"[RAG]   [{i}] Fuente: {source} (chunk {chunk_idx})")
        logger.info(f"[RAG]       Score: {score:.4f}")
        logger.info("[RAG]       Texto completo:")
        for line in chunk["text"].split("\n"):
            logger.info(f"[RAG]         {line}")
    logger.info("-" * 60)

    context = _build_context(retrieved)

    response = await llm_service.generate(question, context, settings, provider)

    logger.info(f"[RAG] Proveedor usado: {response.provider}")
    logger.info("[RAG] Respuesta completa:")
    for line in response.content.split("\n"):
        logger.info(f"[RAG]   {line}")
    logger.info("=" * 60)

    sources = _extract_sources(retrieved)

    return ChatResponse(
        answer=response.content,
        sources=sources,
        provider_used=response.provider,
    )


async def ask_question_stream(question: str, provider: str | None = None):
    """Answer a question with streaming response"""
    settings = get_settings()

    logger.info("=" * 60)
    logger.info(f"[RAG] NUEVA PREGUNTA (streaming): {question}")
    logger.info("-" * 60)

    query_embedding = await embeddings.get_query_embedding(question, settings)

    retrieved = vector_store.search(query_embedding, top_k=settings.retrieval_top_k)
    if not retrieved:
        logger.info("[RAG] CONTEXT: Sin documentos encontrados en el indice")
        logger.info("=" * 60)
        yield "No documents found in the index. Please upload some documents first."
        return

    logger.info(f"[RAG] CONTEXT: {len(retrieved)} chunks recuperados")
    logger.info("-" * 60)
    for i, chunk in enumerate(retrieved, 1):
        source = chunk["metadata"].get("source", "unknown")
        chunk_idx = chunk["metadata"].get("chunk_index", "?")
        score = chunk.get("score", 0)
        logger.info(f"[RAG]   [{i}] Fuente: {source} (chunk {chunk_idx})")
        logger.info(f"[RAG]       Score: {score:.4f}")
        logger.info("[RAG]       Texto completo:")
        for line in chunk["text"].split("\n"):
            logger.info(f"[RAG]         {line}")
    logger.info("-" * 60)

    context = _build_context(retrieved)

    async for chunk in llm_service.generate_stream(
        question, context, settings, provider
    ):
        yield chunk


def _build_context(retrieved: list[dict]) -> str:
    """Build context string from retrieved chunks"""
    context_parts = []
    for i, chunk in enumerate(retrieved, 1):
        source = chunk["metadata"].get("source", "unknown")
        chunk_idx = chunk["metadata"].get("chunk_index", "?")
        score = chunk.get("score", 0)
        context_parts.append(
            f"[Source {i}: {source} (chunk {chunk_idx}, relevance: {score:.2f})]\n{chunk['text']}"
        )
    return "\n\n---\n\n".join(context_parts)


def _extract_sources(retrieved: list[dict]) -> list[Source]:
    """Extract source information from retrieved chunks"""
    sources = []
    for chunk in retrieved:
        metadata = chunk["metadata"]
        text = chunk["text"]
        chunk_text = text[:200] + "..." if len(text) > 200 else text
        sources.append(
            Source(
                document=metadata.get("source", "unknown"),
                doc_id=metadata.get("doc_id", "unknown"),
                chunk_text=chunk_text,
                score=round(chunk.get("score", 0), 4),
                chunk_index=metadata.get("chunk_index", 0),
            )
        )
    return sources


def get_documents() -> list[dict]:
    """List all indexed documents"""
    return vector_store.list_documents()


def delete_document(doc_id: str) -> int:
    """Delete a document from the index"""
    return vector_store.delete_document(doc_id)
