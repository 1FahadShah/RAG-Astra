
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.schemas.document import DocumentListResponse, DocumentResponse
from app.services.document_parser import DocumentParsingError
from app.services.document_processing import (
    DocumentNotFoundError,
    DocumentProcessingError,
    InvalidDocumentStateError,
    process_document,
)
from app.services.document_storage import (
    DocumentUploadError,
    delete_stored_document,
    store_upload,
)

router = APIRouter(
    prefix="/documents",
    tags=["Documents"],
)


async def create_document_upload(
    file: UploadFile,
    db: Session,
    knowledge_base_id: uuid.UUID | None = None,
) -> Document:
    """Store a validated upload and persist its document metadata.

    When a Knowledge Base ID is supplied, its existence is validated
    before the file is written to storage.
    """

    if knowledge_base_id is not None:
        knowledge_base = (
            db.query(KnowledgeBase)
            .filter(KnowledgeBase.id == knowledge_base_id)
            .first()
        )

        if knowledge_base is None:
            raise HTTPException(
                status_code=404,
                detail="Knowledge base not found.",
            )

    stored = None

    try:
        stored = await store_upload(file)

        duplicate_query = db.query(Document)

        if knowledge_base_id is None:
            existing = duplicate_query.filter(
            Document.checksum_sha256 == stored.checksum_sha256,
            Document.knowledge_base_id.is_(None),
        ).first()
        else:
            existing = duplicate_query.filter(
                Document.checksum_sha256 == stored.checksum_sha256,
                Document.knowledge_base_id == knowledge_base_id,
            ).first()

        if existing is not None:
            delete_stored_document(stored.storage_key)
            stored = None

            raise HTTPException(
                status_code=409,
                detail=(
                    "An identical document has already been uploaded "
                    "to this collection."
                ),
            )

        document = Document(
            knowledge_base_id=knowledge_base_id,
            filename=stored.original_filename,
            content_type=stored.content_type,
            file_size_bytes=stored.file_size_bytes,
            checksum_sha256=stored.checksum_sha256,
            storage_key=stored.storage_key,
            status="pending",
        )

        db.add(document)
        db.commit()
        db.refresh(document)

        return document

    except HTTPException:
        if stored is not None:
            delete_stored_document(stored.storage_key)
        raise

    except DocumentUploadError as exc:
        if stored is not None:
            delete_stored_document(stored.storage_key)

        raise HTTPException(
            status_code=exc.status_code,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        try:
            db.rollback()
        finally:
            if stored is not None:
                delete_stored_document(stored.storage_key)

        raise HTTPException(
            status_code=500,
            detail="Unable to persist document metadata.",
        ) from exc


@router.get("", response_model=DocumentListResponse)
def list_documents(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return a paginated list of all document metadata."""

    query = db.query(Document)
    total = query.count()

    documents = (
        query.order_by(
            Document.created_at.desc(),
            Document.id.desc(),
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    return DocumentListResponse(
        items=documents,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post("", response_model=DocumentResponse, status_code=201)
async def upload_document(
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Upload a document without assigning it to a Knowledge Base."""

    return await create_document_upload(
        file=file,
        db=db,
        knowledge_base_id=None,
    )


@router.post(
    "/{document_id}/process",
    response_model=DocumentResponse,
)
def process_document_endpoint(
    document_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Process a stored document and return its updated metadata."""

    try:
        return process_document(db, document_id)

    except DocumentNotFoundError as exc:
        raise HTTPException(
            status_code=404,
            detail=str(exc),
        ) from exc

    except InvalidDocumentStateError as exc:
        raise HTTPException(
            status_code=409,
            detail=str(exc),
        ) from exc

    except (DocumentProcessingError, DocumentParsingError) as exc:
        raise HTTPException(
            status_code=422,
            detail="Document processing failed. Check the stored document.",
        ) from exc

    except Exception as exc:
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during document processing.",
        ) from exc
