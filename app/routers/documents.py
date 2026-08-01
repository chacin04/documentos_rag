import logging

from fastapi import APIRouter, File, HTTPException, UploadFile

from app.models.schemas import (
    DeleteResponse,
    DocumentInfo,
    DocumentListResponse,
    DocumentUploadResponse,
)
from app.services import rag_pipeline

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/documents", tags=["documents"])


@router.post("/upload", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and index a document (PDF or TXT)"""
    if not file.filename:
        raise HTTPException(status_code=400, detail="No filename provided")

    try:
        content = await file.read()
        result = await rag_pipeline.process_upload(content, file.filename)
        return result
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Upload error: {e}")
        raise HTTPException(status_code=500, detail="Failed to process document")


@router.get("", response_model=DocumentListResponse)
async def list_documents():
    """List all indexed documents"""
    try:
        docs = rag_pipeline.get_documents()
        document_infos = [
            DocumentInfo(
                doc_id=d["doc_id"],
                filename=d["source"],
                chunks=d["chunks"],
                file_type="indexed",
            )
            for d in docs
        ]
        return DocumentListResponse(documents=document_infos, total=len(document_infos))
    except Exception as e:
        logger.error(f"List documents error: {e}")
        raise HTTPException(status_code=500, detail="Failed to list documents")


@router.delete("/{doc_id}", response_model=DeleteResponse)
async def delete_document(doc_id: str):
    """Delete a document from the index"""
    try:
        chunks_removed = rag_pipeline.delete_document(doc_id)
        if chunks_removed == 0:
            raise HTTPException(status_code=404, detail=f"Document {doc_id} not found")
        return DeleteResponse(doc_id=doc_id, chunks_removed=chunks_removed)
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Delete document error: {e}")
        raise HTTPException(status_code=500, detail="Failed to delete document")
