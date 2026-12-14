
import logging

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy.orm import Session

from app.db.session import get_db
from app.llm.errors import LLMProviderError
from app.models.knowledge_base import KnowledgeBase
from app.schemas.answer import AnswerRequest, AnswerResponse
from app.services.answer_generation import generate_grounded_answer
from app.services.evidence import build_evidence
from app.services.hybrid_retrieval import retrieve_hybrid_chunks
from app.services.semantic_retrieval import RetrievalInputError


logger = logging.getLogger(__name__)

router = APIRouter(tags=["Answers"])


@router.post("/answer", response_model=AnswerResponse)
def generate_answer(
    request: AnswerRequest,
    db: Session = Depends(get_db),
) -> AnswerResponse:
    """Retrieve evidence and generate a grounded answer."""

    if request.knowledge_base_id is not None:
        knowledge_base = (
            db.query(KnowledgeBase)
            .filter(
                KnowledgeBase.id == request.knowledge_base_id
            )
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

        evidence = build_evidence(chunks)

        return generate_grounded_answer(
            query=request.query,
            evidence=evidence,
        )

    except RetrievalInputError as exc:
        raise HTTPException(
            status_code=422,
            detail=str(exc),
        ) from exc

    except LLMProviderError as exc:
        logger.exception(
            "Answer generation provider failed: %s",
            exc.provider,
        )
        raise HTTPException(
            status_code=502,
            detail="The answer generation provider could not complete the request.",
        ) from exc

    except Exception as exc:
        logger.exception("Answer generation failed")
        raise HTTPException(
            status_code=500,
            detail="An internal error occurred during answer generation.",
        ) from exc
