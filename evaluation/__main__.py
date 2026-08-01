import asyncio

from app.config import get_settings
from app.services import document_processor, embeddings, vector_store
from evaluation.rag_evaluator import run_evaluation

TEST_DOCUMENT = (
    "Python es un lenguaje de programación interpretado, de alto nivel "
    "y de propósito general. Fue creado por Guido van Rossum y lanzado "
    "por primera vez en 1991. Python enfatiza la legibilidad del código "
    "con su notable uso de indentación significativa.\n\n"
    "Python soporta múltiples paradigmas de programación, incluyendo "
    "programación orientada a objetos, programación imperativa y "
    "programación funcional. Tiene un tipado dinámico y una gestión "
    "automática de memoria.\n\n"
    "Entre las características principales de Python se encuentran: "
    "sintaxis clara y legible, gran biblioteca estándar, compatibilidad "
    "con múltiples plataformas, y una comunidad activa de desarrolladores. "
    "Python es ampliamente utilizado en desarrollo web, ciencia de datos, "
    "inteligencia artificial, automatización y scripting.\n\n"
    "La versión actual de Python es la 3.x, que introdujo mejoras "
    "significativas respecto a Python 2.x, incluyendo mejor soporte "
    "para Unicode, print como función, y división entera por defecto."
)


async def setup_and_evaluate():
    settings = get_settings()
    local_persist_dir = "./data/chroma_eval"
    vector_store.init_store(local_persist_dir)

    print("Indexando documento de prueba...")
    chunks = document_processor.chunk_text(
        TEST_DOCUMENT,
        chunk_size=settings.chunk_size,
        chunk_overlap=settings.chunk_overlap,
        source_filename="test_python.txt",
    )

    chunk_embeddings = await embeddings.get_embeddings(
        [c["text"] for c in chunks], settings
    )

    vector_store.add_documents("eval_doc", chunks, chunk_embeddings)
    print(f"Indexados {len(chunks)} chunks\n")

    print("Ejecutando evaluación...")
    report = await run_evaluation()
    return report


if __name__ == "__main__":
    asyncio.run(setup_and_evaluate())
