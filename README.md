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
- **Logs descriptivos**: Información detallada del contexto RAG en consola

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
- (Opcional) Servidor LLM local (Ollama, vLLM, LM Studio, etc.)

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
# Editar .env con tus configuraciones

# Levantar con docker-compose
docker compose up --build -d

# Ver logs en tiempo real
docker compose logs -f
```

## Configuración

### Variables de Entorno

El archivo `.env` contiene todas las configuraciones. Docker Compose lo lee automáticamente.

```env
# OpenAI (opcional)
OPENAI_API_KEY=
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4o

# Anthropic (opcional)
ANTHROPIC_API_KEY=
ANTHROPIC_MODEL=claude-3-5-sonnet-20241022

# Local LLM (Ollama, vLLM, LM Studio, etc.)
LOCAL_LLM_BASE_URL=http://localhost:11434/v1
LOCAL_LLM_MODEL=nvidia/nemotron-3-nano-4b
LOCAL_LLM_API_KEY=not-needed

# Prioridad de proveedores (comma-separated)
LLM_PROVIDER_PRIORITY=local,openai,anthropic

# Embeddings
EMBEDDING_MODEL_OPENAI=text-embedding-3-small
EMBEDDING_MODEL_LOCAL=all-MiniLM-L6-v2

# Vector Store
CHROMA_PERSIST_DIR=/app/data/chroma

# RAG
CHUNK_SIZE=500
CHUNK_OVERLAP=50
RETRIEVAL_TOP_K=2

# LLM
LLM_TIMEOUT_SECONDS=30
LLM_MAX_RETRIES=3
LLM_TEMPERATURE=0.1

# App
APP_ENV=production
LOG_LEVEL=INFO
MAX_UPLOAD_SIZE_MB=50
RATE_LIMIT_REQUESTS_PER_MINUTE=100
```

### Usar con LM Studio (local)

1. Descargar e instalar [LM Studio](https://lmstudio.ai/)
2. Descargar un modelo (ej: `nvidia/nemotron-3-nano-4b`)
3. Iniciar el servidor local (Settings → Local Server → Start Server)
4. Configurar `.env`:
   ```env
   LOCAL_LLM_BASE_URL=http://localhost:1234/v1
   LOCAL_LLM_MODEL=nvidia/nemotron-3-nano-4b
   LLM_PROVIDER_PRIORITY=local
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

# Eliminar documento
curl -X DELETE "http://localhost:8000/documents/{doc_id}"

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

### Logs del RAG

El sistema registra información detallada del contexto RAG en los logs:

```
============================================================
[RAG] NUEVA PREGUNTA: ¿Quién es el CEO de Cyberdyne?
------------------------------------------------------------
[RAG] CONTEXT: 2 chunks recuperados
------------------------------------------------------------
[RAG]   [1] Fuente: manual_cyberdyne.txt (chunk 1)
[RAG]       Score: 0.5285
[RAG]       Texto completo:
[RAG]         ogotá (20 empleados).
[RAG]         2. JERARQUÍA ORGANIZACIONAL
[RAG]         La dirección ejecutiva está a cargo de Alejandro Vega...
------------------------------------------------------------
[RAG] Proveedor usado: openai
[RAG] Respuesta completa:
[RAG]   El CEO de Cyberdyne Systems es Alejandro Vega.
============================================================
```

Para ver los logs:
```bash
# Docker
docker compose logs -f

# Desarrollo
uv run fastapi dev app/main.py  # Los logs aparecen en consola
```

## Evaluación del RAG

El sistema incluye evaluación automatizada del retrieval:

```bash
# Ejecutar evaluación
uv run python -m evaluation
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
│   │   └── rag_pipeline.py        # RAG orchestration, logging
│   ├── routers/
│   │   ├── documents.py           # /documents endpoints
│   │   └── chat.py                # /chat endpoint
│   ├── middleware/
│   │   └── error_handler.py       # Error handling, rate limiting
│   └── utils/
│       └── text_processing.py     # Text utilities
├── tests/                         # Test suite (11 tests)
├── evaluation/                    # RAG evaluation
│   ├── test_cases.json            # Test questions
│   ├── rag_evaluator.py           # Evaluation logic
│   └── __main__.py                # Entry point
├── data/
│   └── chroma/                    # ChromaDB persistence (bind mount)
├── uploads/                       # Uploaded documents (bind mount)
├── Dockerfile
├── docker-compose.yml
├── pyproject.toml
├── uv.lock
├── .env
├── .env.example
├── .gitignore
└── README.md
```

## Docker

### docker-compose.yml

```yaml
services:
  app:
    build: .
    network_mode: host
    env_file:
      - .env
    volumes:
      - ./data/chroma:/app/data/chroma
      - ./uploads:/app/uploads
    restart: unless-stopped
```

- **network_mode: host**: El container comparte la red del host, así `localhost` funciona igual
- **env_file**: Lee variables directamente del archivo `.env`
- **volumes**: Bind mounts para persistir datos en el host

### Persistencia de Datos

- `./data/chroma/`: Base de datos ChromaDB (vectores y embeddings)
- `./uploads/`: Documentos subidos

### Comandos Docker

```bash
# Levantar
docker compose up --build -d

# Ver logs
docker compose logs -f

# Detener
docker compose down

# Reconstruir después de cambios
docker compose down && docker compose up --build -d
```

## Seguridad

- **API Keys**: Variables de entorno, nunca en código
- **Input Validation**: Pydantic models, file type checking
- **Rate Limiting**: 100 requests/minuto por IP (configurable)
- **File Upload**: Límite de tamaño, validación de tipo
- **env_file**: Secrets no expuestos en docker-compose.yml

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
10. **Prompt Engineering**: Mejorar system prompt para modelos pequeños

## License

MIT
