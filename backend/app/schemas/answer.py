from uuid import UUID

from pydantic import BaseModel, Field

from app.schemas.search import HybridSearchRequest


class AnswerRequest(HybridSearchRequest):
    """Request for an evidence-grounded answer."""


class AnswerCitation(BaseModel):
    """Source metadata associated with an answer citation."""

    citation_id: str = Field(pattern=r"^E[1-9]\d*$")

    chunk_id: UUID
    document_id: UUID

    filename: str = Field(min_length=1, max_length=255)
    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None


class AnswerResponse(BaseModel):
    """Structured response containing an answer and its citations."""

    query: str
    answer: str

    citations: list[AnswerCitation]

    insufficient_evidence: bool
    evidence_count: int = Field(ge=0)