
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.models.knowledge_base import KnowledgeBase
from app.schemas.search import (
    HybridSearchRequest,
    HybridSearchResponse,
    HybridSearchResult,
)
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.semantic_retrieval import (
    MAX_RETRIEVAL_LIMIT,
    RetrievalInputError,
)

logger = logging.getLogger(__name__)

router = APIRouter(tags=["Search"])


@router.post("/search", response_model=HybridSearchResponse)
def hybrid_search(
    request: HybridSearchRequest,
    db: Session = Depends(get_db),
) -> HybridSearchResponse:
    """Run hybrid retrieval globally or within one Knowledge Base."""

    candidate_limit = (
        request.candidate_limit
        if request.candidate_limit is not None
        else min(request.limit * 4, MAX_RETRIEVAL_LIMIT)
    )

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
        results = retrieve_hybrid_chunks(
            db=db,
            query=request.query,
            limit=request.limit,
            candidate_limit=request.candidate_limit,
            rrf_k=request.rrf_k,
            knowledge_base_id=request.knowledge_base_id,
        )

        response_items = [
            HybridSearchResult.model_validate(
                item,
                from_attributes=True,
            )
            for item in results
        ]

        return HybridSearchResponse(
            query=request.query,
            items=response_items,
            limit=request.limit,
            candidate_limit=candidate_limit,
            rrf_k=request.rrf_k,
            returned=len(response_items),
        )

    except RetrievalInputError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except Exception as exc:
        logger.exception("Hybrid search failed")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during hybrid search.",
        ) from exc
