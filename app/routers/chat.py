import logging

from fastapi import APIRouter, HTTPException
from fastapi.responses import StreamingResponse

from app.models.schemas import ChatRequest, ChatResponse
from app.services import rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(tags=["chat"])


@router.post("/chat", response_model=ChatResponse)
async def chat(request: ChatRequest):
    """Answer a question using RAG over indexed documents"""
    try:
        result = await rag_pipeline.ask_question(request.question, request.provider)
        return result
    except RuntimeError as e:
        logger.error(f"Chat error: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected chat error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process question")


@router.post("/chat/stream")
async def chat_stream(request: ChatRequest):
    """Answer a question with streaming response"""
    try:
        async def generate():
            async for chunk in rag_pipeline.ask_question_stream(
                request.question, request.provider
            ):
                yield chunk

        return StreamingResponse(generate(), media_type="text/plain")
    except RuntimeError as e:
        logger.error(f"Streaming error: {e}")
        raise HTTPException(status_code=503, detail=str(e))
    except Exception as e:
        logger.error(f"Unexpected streaming error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process question")
