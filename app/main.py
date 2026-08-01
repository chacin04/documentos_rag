import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.config import get_settings
from app.middleware.error_handler import error_handler_middleware, rate_limit_middleware
from app.routers import chat, documents
from app.services import llm_service, vector_store


def setup_logging(level: str):
    """Configure application logging"""
    logging.basicConfig(
        level=getattr(logging, level.upper()),
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Application lifespan events"""
    settings = get_settings()
    setup_logging(settings.log_level)
    logger = logging.getLogger(__name__)

    logger.info("Starting Document Assistant service...")

    vector_store.init_store(settings.chroma_persist_dir)
    llm_service.init_clients(settings)

    logger.info("Service initialized successfully")
    yield
    logger.info("Shutting down Document Assistant service...")


app = FastAPI(
    title="Document Assistant",
    description="RAG-based Document Assistant with multi-LLM support",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.middleware("http")(error_handler_middleware)
app.middleware("http")(rate_limit_middleware)

app.include_router(documents.router)
app.include_router(chat.router)


@app.get("/health")
async def health():
    """Health check endpoint"""
    from app.models.schemas import HealthResponse
    from app.services.vector_store import get_store_stats

    providers = llm_service.get_provider_status()
    store_stats = get_store_stats()

    return HealthResponse(
        status="healthy",
        providers=providers,
        vector_store=f"connected ({store_stats['total_chunks']} chunks)",
    )


@app.get("/")
async def root():
    """Root endpoint"""
    return {
        "service": "Document Assistant",
        "version": "0.1.0",
        "docs": "/docs",
    }
