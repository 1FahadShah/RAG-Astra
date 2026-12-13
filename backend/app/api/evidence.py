import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.knowledge_base import KnowledgeBase
from app.schemas.evidence import EvidenceCollection
from app.schemas.search import HybridSearchRequest
from app.services.evidence import build_evidence
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.semantic_retrieval import (
    MAX_RETRIEVAL_LIMIT,
    RetrievalInputError,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Evidence"])


@router.post("/evidence", response_model=EvidenceCollection)
def retrieve_evidence(
    request: HybridSearchRequest,
    db: Session = Depends(get_db),
) -> EvidenceCollection:
    """Retrieve ranked chunks and return them as traceable evidence."""

    if request.knowledge_base_id is not None:
        knowledge_base = (
            db.query(KnowledgeBase)
            .filter(KnowledgeBase.id == request.knowledge_base_id)
            .first()
        )

        if knowledge_base is None:
            raise HTTPException(
                status_code=404,
                detail="Knowledge base not found.",
            )

    try:
        chunks = retrieve_hybrid_chunks(
            db=db,
            query=request.query,
            limit=request.limit,
            candidate_limit=request.candidate_limit,
            rrf_k=request.rrf_k,
            knowledge_base_id=request.knowledge_base_id,
        )

        return build_evidence(chunks)

    except RetrievalInputError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Evidence retrieval failed")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during evidence retrieval.",
        ) from exc