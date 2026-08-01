import logging
from dataclasses import dataclass

from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from app.config import Settings

logger = logging.getLogger(__name__)

_openai_client = None
_anthropic_client = None
_local_client = None


@dataclass
class LLMResponse:
    content: str
    provider: str
    model: str


def init_clients(settings: Settings):
    """Initialize LLM clients based on configuration"""
    global _openai_client, _anthropic_client, _local_client

    if settings.openai_api_key:
        from openai import AsyncOpenAI

        _openai_client = AsyncOpenAI(
            api_key=settings.openai_api_key,
            base_url=settings.openai_base_url,
        )
        logger.info(f"OpenAI client initialized (model: {settings.openai_model})")

    if settings.anthropic_api_key:
        from anthropic import AsyncAnthropic

        _anthropic_client = AsyncAnthropic(api_key=settings.anthropic_api_key)
        logger.info(f"Anthropic client initialized (model: {settings.anthropic_model})")

    from openai import AsyncOpenAI

    _local_client = AsyncOpenAI(
        api_key=settings.local_llm_api_key,
        base_url=settings.local_llm_base_url,
    )
    logger.info(f"Local LLM client initialized (url: {settings.local_llm_base_url})")


def get_provider_status() -> dict[str, bool]:
    """Check which providers are available"""
    return {
        "openai": _openai_client is not None,
        "anthropic": _anthropic_client is not None,
        "local": _local_client is not None,
    }


async def generate(
    question: str,
    context: str,
    settings: Settings,
    provider_override: str | None = None,
) -> LLMResponse:
    """Generate response with fallback between providers"""
    providers = (
        [provider_override] if provider_override else settings.provider_priority_list
    )

    errors = []
    for provider_name in providers:
        try:
            return await _try_provider(provider_name, question, context, settings)
        except Exception as e:
            logger.warning(f"Provider '{provider_name}' failed: {e}")
            errors.append(f"{provider_name}: {str(e)}")
            continue

    raise RuntimeError(f"All LLM providers failed: {'; '.join(errors)}")


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=1, max=10),
    retry=retry_if_exception_type((TimeoutError, ConnectionError)),
)
async def _try_provider(
    provider_name: str, question: str, context: str, settings: Settings
) -> LLMResponse:
    """Try a specific provider with retry logic"""
    messages = _build_messages(question, context)

    match provider_name:
        case "openai":
            if _openai_client is None:
                raise RuntimeError("OpenAI client not configured")
            return await _generate_openai(messages, settings)
        case "anthropic":
            if _anthropic_client is None:
                raise RuntimeError("Anthropic client not configured")
            return await _generate_anthropic(messages, settings)
        case "local":
            if _local_client is None:
                raise RuntimeError("Local LLM client not configured")
            return await _generate_local(messages, settings)
        case _:
            raise ValueError(f"Unknown provider: {provider_name}")


def _build_messages(question: str, context: str) -> list[dict]:
    """Build message list for LLM"""
    system_prompt = (
        "You are a helpful document assistant. "
        "Answer questions based ONLY on the provided context.\n\n"
        "Rules:\n"
        "1. If the answer is not in the context, say "
        "'I don't have enough information to answer this question "
        "based on the available documents.'\n"
        "2. Always cite your sources by referencing the document name and chunk number.\n"
        "3. Be concise and accurate.\n"
        "4. Format your answer clearly."
    )

    user_prompt = f"""Context from documents:
{context}

Question: {question}

Answer based on the context above, citing the source documents:"""

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt},
    ]


async def _generate_openai(messages: list[dict], settings: Settings) -> LLMResponse:
    """Generate response using OpenAI API"""
    response = await _openai_client.chat.completions.create(
        model=settings.openai_model,
        messages=messages,
        temperature=settings.llm_temperature,
        max_tokens=1000,
    )

    content = response.choices[0].message.content
    if not content or not content.strip():
        raise ValueError("Empty response from OpenAI")

    return LLMResponse(
        content=content.strip(),
        provider="openai",
        model=settings.openai_model,
    )


async def _generate_anthropic(messages: list[dict], settings: Settings) -> LLMResponse:
    """Generate response using Anthropic API"""
    system_msg = messages[0]["content"]
    user_msgs = messages[1:]

    response = await _anthropic_client.messages.create(
        model=settings.anthropic_model,
        max_tokens=1000,
        system=system_msg,
        messages=user_msgs,
        temperature=settings.llm_temperature,
    )

    content = response.content[0].text
    if not content or not content.strip():
        raise ValueError("Empty response from Anthropic")

    return LLMResponse(
        content=content.strip(),
        provider="anthropic",
        model=settings.anthropic_model,
    )


async def _generate_local(messages: list[dict], settings: Settings) -> LLMResponse:
    """Generate response using local OpenAI-compatible API"""
    response = await _local_client.chat.completions.create(
        model=settings.local_llm_model,
        messages=messages,
        temperature=settings.llm_temperature,
        max_tokens=4096,
    )

    message = response.choices[0].message
    content = message.content

    if hasattr(message, "reasoning_content") and message.reasoning_content:
        if not content or not content.strip():
            content = message.reasoning_content

    if not content or not content.strip():
        raise ValueError("Empty response from local LLM")

    return LLMResponse(
        content=content.strip(),
        provider="local",
        model=settings.local_llm_model,
    )


async def generate_stream(
    question: str,
    context: str,
    settings: Settings,
    provider_override: str | None = None,
):
    """Generate streaming response"""
    providers = (
        [provider_override] if provider_override else settings.provider_priority_list
    )

    for provider_name in providers:
        try:
            async for chunk in _stream_provider(
                provider_name, question, context, settings
            ):
                yield chunk
            return
        except Exception as e:
            logger.warning(f"Streaming provider '{provider_name}' failed: {e}")
            continue

    raise RuntimeError("All LLM providers failed for streaming")


async def _stream_provider(
    provider_name: str, question: str, context: str, settings: Settings
):
    """Stream from a specific provider"""
    messages = _build_messages(question, context)

    match provider_name:
        case "openai":
            if _openai_client is None:
                raise RuntimeError("OpenAI client not configured")
            stream = await _openai_client.chat.completions.create(
                model=settings.openai_model,
                messages=messages,
                temperature=settings.llm_temperature,
                max_tokens=1000,
                stream=True,
            )
            async for chunk in stream:
                if chunk.choices[0].delta.content:
                    yield chunk.choices[0].delta.content

        case "anthropic":
            if _anthropic_client is None:
                raise RuntimeError("Anthropic client not configured")
            system_msg = messages[0]["content"]
            user_msgs = messages[1:]
            async with _anthropic_client.messages.stream(
                model=settings.anthropic_model,
                max_tokens=1000,
                system=system_msg,
                messages=user_msgs,
                temperature=settings.llm_temperature,
            ) as stream:
                async for text in stream.text_stream:
                    yield text

        case "local":
            if _local_client is None:
                raise RuntimeError("Local LLM client not configured")
            stream = await _local_client.chat.completions.create(
                model=settings.local_llm_model,
                messages=messages,
                temperature=settings.llm_temperature,
                max_tokens=4096,
                stream=True,
            )
            async for chunk in stream:
                delta = chunk.choices[0].delta
                if delta.content:
                    yield delta.content
                elif hasattr(delta, "reasoning_content") and delta.reasoning_content:
                    yield delta.reasoning_content

        case _:
            raise ValueError(f"Unknown provider: {provider_name}")
