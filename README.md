# Document Assistant - RAG Microservice

Microservicio de Asistente Documental con RAG (Retrieval-Augmented Generation) que permite subir documentos y hacer preguntas sobre ellos, con respuestas citando la fuente.

## Características

- **Upload de documentos**: Soporte para PDF y texto plano
- **RAG Pipeline**: Chunking, embeddings, retrieval y generación con citas
- **Multi-LLM**: 3 proveedores con fallback configurable (OpenAI, Anthropic, Local)
- **Embeddings con fallback**: OpenAI → sentence-transformers local
- **Evaluación automatizada**: Métricas de relevancia del retrieval
- **Streaming**: Respuestas en streaming para mejor UX
- **Rate limiting**: Protección básica contra abuso

## Arquitectura

```
┌─────────────────────────────────────────────────────────────┐
│                     FastAPI Application                      │
├─────────────────────────────────────────────────────────────┤
│  /documents/upload    /chat    /chat/stream    /health      │
├─────────────────────────────────────────────────────────────┤
│                    RAG Pipeline                              │
│  ┌──────────┐  ┌──────────┐  ┌──────────┐  ┌──────────┐   │
│  │ Document │  │Embeddings│  │  Vector  │  │   LLM    │   │
│  │Processor │→ │ Fallback │→ │  Store   │→ │ Fallback │   │
│  │(PDF/TXT) │  │(API/Local│  │(ChromaDB)│  │(3 providers)│
│  └──────────┘  └──────────┘  └──────────┘  └──────────┘   │
└─────────────────────────────────────────────────────────────┘
```

### Decisiones de Arquitectura

| Decisión | Elección | Justificación |
|----------|----------|---------------|
| **Vector Store** | ChromaDB | Simple, in-process, good for development. Easy to swap to Milvus for production. |
| **Embeddings** | OpenAI → sentence-transformers | Fallback automático: usa API si hay key, sino modelo local |
| **LLM Providers** | OpenAI + Anthropic + Local | Máxima flexibilidad, fallback configurable |
| **Chunking** | 500 chars, 50 overlap | Balance entre contexto y precisión |
| **PDF Parsing** | PyPDF2 | Ligero, suficiente para la mayoría de PDFs |
| **Rate Limiting** | In-memory | Simple, sin dependencias externas |

### Trade-offs

| Trade-off | Decisión Actual | Mejora Futura |
|-----------|-----------------|---------------|
| ChromaDB vs Milvus | ChromaDB (simple) | Milvus for production scale |
| In-memory caching | No caching | Redis + semantic caching |
| Single embedding model | OpenAI + local fallback | Support multiple embedding models |
| Basic chunking | Fixed size | Semantic chunking, overlap optimization |
| No authentication | None | JWT/API key authentication |
| Sync processing | Sync upload | Async processing with task queue |

## Requisitos

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- (Opcional) API keys de OpenAI y/o Anthropic
- (Opcional) Servidor LLM local (Ollama, vLLM, etc.)

## Instalación

### Con uv (recomendado)

```bash
# Clonar repositorio
git clone <repo-url>
cd prueba_tecnica_ai_ks2

# Copiar variables de entorno
cp .env.example .env

# Instalar dependencias
uv sync

# Ejecutar en desarrollo
uv run fastapi dev app/main.py
```

### Con Docker

```bash
# Copiar variables de entorno
cp .env.example .env
# Editar .env con tus API keys (opcional)

# Levantar con docker-compose
docker compose up --build

# O solo docker
docker build -t document-assistant .
docker run -p 8000:8000 --env-file .env document-assistant
```

## Configuración

### Variables de Entorno

```env
# LLM Providers (todos opcionales, al menos uno requerido)
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o

ANTHROPIC_API_KEY=sk-ant-...
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022

LOCAL_LLM_BASE_URL=http://localhost:11434/v1
LOCAL_LLM_MODEL=llama3
LOCAL_LLM_API_KEY=not-needed

# Prioridad de proveedores (fallback order)
LLM_PROVIDER_PRIORITY=local,openai,anthropic

# Embeddings (OpenAI → local fallback)
EMBEDDING_MODEL_OPENAI=text-embedding-3-small
EMBEDDING_MODEL_LOCAL=all-MiniLM-L6-v2

# RAG Configuration
CHUNK_SIZE=500
CHUNK_OVERLAP=50
RETRIEVAL_TOP_K=5
```

### Usar con Ollama (local)

```bash
# Instalar Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Descargar modelo
ollama pull llama3

# Configurar .env
LOCAL_LLM_BASE_URL=http://localhost:11434/v1
LOCAL_LLM_MODEL=llama3
LLM_PROVIDER_PRIORITY=local
```

## Uso

### API Endpoints

```bash
# Subir documento
curl -X POST "http://localhost:8000/documents/upload" \
  -F "file=@documento.pdf"

# Listar documentos
curl "http://localhost:8000/documents"

# Hacer pregunta
curl -X POST "http://localhost:8000/chat" \
  -H "Content-Type: application/json" \
  -d '{"question": "¿Cuál es el tema principal del documento?"}'

# Streaming
curl -X POST "http://localhost:8000/chat/stream" \
  -H "Content-Type: application/json" \
  -d '{"question": "Resume los puntos clave"}'

# Health check
curl "http://localhost:8000/health"
```

### Documentación Interactiva

Visita `http://localhost:8000/docs` para la documentación Swagger UI.

## Evaluación del RAG

El sistema incluye evaluación automatizada del retrieval:

```bash
# Ejecutar evaluación
uv run python -m evaluation.rag_evaluator
```

### Métricas

- **Retrieval Relevance**: Similitud coseno promedio entre query y chunks recuperados
- **Top Score**: Score del chunk más relevante
- **Pass Rate**: Porcentaje de preguntas con retrieval adecuado

### Test Cases

1. **Factual**: Pregunta simple sobre contenido del documento
2. **Summary**: Pregunta que requiere múltiples chunks
3. **Specific**: Pregunta que requiere cita específica
4. **Unanswerable**: Pregunta sin respuesta en los documentos
5. **Analytical**: Pregunta analítica sobre el documento

## Desarrollo

### Ejecutar Tests

```bash
uv run pytest
```

### Linting

```bash
uv run ruff check .
uv run ruff format .
```

### Estructura del Proyecto

```
prueba_tecnica_ai_ks2/
├── app/
│   ├── main.py                    # FastAPI app, lifespan
│   ├── config.py                  # Settings (pydantic-settings)
│   ├── models/
│   │   └── schemas.py             # Pydantic models
│   ├── services/
│   │   ├── document_processor.py  # PDF/text parsing, chunking
│   │   ├── embeddings.py          # OpenAI → local fallback
│   │   ├── vector_store.py        # ChromaDB integration
│   │   ├── llm_service.py         # Multi-provider con fallback
│   │   └── rag_pipeline.py        # RAG orchestration
│   ├── routers/
│   │   ├── documents.py           # /documents endpoints
│   │   └── chat.py                # /chat endpoint
│   ├── middleware/
│   │   └── error_handler.py       # Error handling, rate limiting
│   └── utils/
│       └── text_processing.py     # Text utilities
├── tests/                         # Test suite
├── evaluation/                    # RAG evaluation
│   ├── test_cases.json            # Test questions
│   └── rag_evaluator.py           # Evaluation logic
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
└── .env.example
```

## Seguridad

- **API Keys**: Variables de entorno, nunca en código
- **Input Validation**: Pydantic models, file type checking
- **Rate Limiting**: 100 requests/minuto por IP (configurable)
- **File Upload**: Límite de tamaño, validación de tipo

## Qué Mejoraría con Más Tiempo

1. **Autenticación**: JWT/API keys para endpoints
2. **Caching**: Redis + semantic caching para reducir costos
3. **Async Processing**: Celery/task queue para uploads grandes
4. **Semantic Chunking**: Chunking basado en significado
5. **Multi-embedding**: Soporte para múltiples modelos de embeddings
6. **Monitoring**: Métricas de Prometheus, logging estructurado
7. **CI/CD**: GitHub Actions para tests y deploy
8. **MCP Server**: Exponer funcionalidad como MCP skill
9. **Threat Model**: Mitigación de prompt injection avanzada

## License

MIT
