import logging

from app.config import Settings

logger = logging.getLogger(__name__)

_local_model = None


def _get_local_model(model_name: str):
    """Get or initialize local sentence-transformers model"""
    global _local_model
    if _local_model is None:
        from sentence_transformers import SentenceTransformer

        logger.info(f"Loading local embedding model: {model_name}")
        _local_model = SentenceTransformer(model_name)
    return _local_model


async def get_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    """Get embeddings with automatic fallback: OpenAI -> local"""
    if settings.openai_api_key:
        try:
            return await _get_openai_embeddings(texts, settings)
        except Exception as e:
            logger.warning(f"OpenAI embeddings failed: {e}, falling back to local")

    return _get_local_embeddings(texts, settings)


async def get_query_embedding(query: str, settings: Settings) -> list[float]:
    """Get embedding for a single query"""
    embeddings = await get_embeddings([query], settings)
    return embeddings[0]


async def _get_openai_embeddings(
    texts: list[str], settings: Settings
) -> list[list[float]]:
    """Get embeddings from OpenAI API"""
    from openai import AsyncOpenAI

    client = AsyncOpenAI(api_key=settings.openai_api_key, base_url=settings.openai_base_url)

    response = await client.embeddings.create(
        model=settings.embedding_model_openai,
        input=texts,
    )

    return [item.embedding for item in response.data]


def _get_local_embeddings(texts: list[str], settings: Settings) -> list[list[float]]:
    """Get embeddings from local sentence-transformers model"""
    model = _get_local_model(settings.embedding_model_local)
    embeddings = model.encode(texts, show_progress_bar=False)
    return embeddings.tolist()
