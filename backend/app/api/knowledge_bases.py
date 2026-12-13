
import uuid

from fastapi import APIRouter, Depends, File, HTTPException, Query, UploadFile, status
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase
from app.schemas.document import DocumentListResponse, DocumentResponse
from app.schemas.knowledge_base import (
    KnowledgeBaseCreate,
    KnowledgeBaseListResponse,
    KnowledgeBaseResponse,
    KnowledgeBaseUpdate,
)
from app.services.document_parser import DocumentParsingError
from app.services.document_processing import (
    DocumentNotFoundError,
    DocumentProcessingError,
    InvalidDocumentStateError,
    process_document,
)
from app.api.documents import create_document_upload

router = APIRouter(
    prefix="/knowledge-bases",
    tags=["Knowledge Bases"],
)


@router.post(
    "",
    response_model=KnowledgeBaseResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_knowledge_base(
    payload: KnowledgeBaseCreate,
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Create a knowledge base."""

    knowledge_base = KnowledgeBase(
        name=payload.name,
        description=payload.description,
    )

    try:
        db.add(knowledge_base)
        db.commit()
        db.refresh(knowledge_base)
        return knowledge_base
    except Exception:
        db.rollback()
        raise


@router.get("", response_model=KnowledgeBaseListResponse)
def list_knowledge_bases(
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> KnowledgeBaseListResponse:
    """Return a paginated list of knowledge bases."""

    query = db.query(KnowledgeBase)
    total = query.count()

    items = (
        query.order_by(
            KnowledgeBase.created_at.desc(),
            KnowledgeBase.id.desc(),
        )
        .offset(offset)
        .limit(limit)
        .all()
    )

    return KnowledgeBaseListResponse(
        items=items,
        total=total,
        limit=limit,
        offset=offset,
    )


@router.post(
    "/{knowledge_base_id}/documents",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
)
async def upload_knowledge_base_document(
    knowledge_base_id: uuid.UUID,
    file: UploadFile = File(...),
    db: Session = Depends(get_db),
) -> DocumentResponse:
    """Upload a document into a specific knowledge base."""

    return await create_document_upload(
        file=file,
        db=db,
        knowledge_base_id=knowledge_base_id,
    )


@router.get(
    "/{knowledge_base_id}/documents",
    response_model=DocumentListResponse,
)
def list_knowledge_base_documents(
    knowledge_base_id: uuid.UUID,
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return paginated documents belonging to one knowledge base."""

    knowledge_base = (
        db.query(KnowledgeBase)
        .filter(KnowledgeBase.id == knowledge_base_id)
        .first()
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        )

    query = db.query(Document).filter(
        Document.knowledge_base_id == knowledge_base_id
    )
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


@router.get(
    "/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse,
)
def get_knowledge_base(
    knowledge_base_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Retrieve one knowledge base."""

    knowledge_base = (
        db.query(KnowledgeBase)
        .filter(KnowledgeBase.id == knowledge_base_id)
        .first()
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        )

    return knowledge_base


@router.patch(
    "/{knowledge_base_id}",
    response_model=KnowledgeBaseResponse,
)
def update_knowledge_base(
    knowledge_base_id: uuid.UUID,
    payload: KnowledgeBaseUpdate,
    db: Session = Depends(get_db),
) -> KnowledgeBaseResponse:
    """Partially update a knowledge base."""

    knowledge_base = (
        db.query(KnowledgeBase)
        .filter(KnowledgeBase.id == knowledge_base_id)
        .first()
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        )

    updates = payload.model_dump(exclude_unset=True)

    if not updates:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="At least one field must be provided.",
        )

    for field, value in updates.items():
        setattr(knowledge_base, field, value)

    try:
        db.commit()
        db.refresh(knowledge_base)
        return knowledge_base
    except Exception:
        db.rollback()
        raise


@router.delete(
    "/{knowledge_base_id}",
    status_code=status.HTTP_204_NO_CONTENT,
)
def delete_knowledge_base(
    knowledge_base_id: uuid.UUID,
    db: Session = Depends(get_db),
) -> None:
    """Delete an empty knowledge base."""

    knowledge_base = (
        db.query(KnowledgeBase)
        .filter(KnowledgeBase.id == knowledge_base_id)
        .first()
    )

    if knowledge_base is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Knowledge base not found.",
        )

    document_count = (
        db.query(Document)
        .filter(Document.knowledge_base_id == knowledge_base_id)
        .count()
    )

    if document_count:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete a knowledge base containing documents.",
        )

    try:
        db.delete(knowledge_base)
        db.commit()
    except IntegrityError as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Cannot delete a knowledge base containing documents.",
        ) from exc
    except Exception:
        db.rollback()
        raise
