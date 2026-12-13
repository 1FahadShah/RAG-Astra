
from uuid import UUID

from pydantic import BaseModel, Field


class EvidenceItem(BaseModel):
    """A traceable piece of source evidence returned by retrieval."""

    citation_id: str = Field(pattern=r"^E[1-9]\d*$")

    chunk_id: UUID
    document_id: UUID

    filename: str = Field(min_length=1, max_length=255)
    chunk_index: int = Field(ge=0)

    text: str = Field(min_length=1)

    page_number: int | None = Field(default=None, ge=1)
    section_title: str | None = None

    semantic_rank: int | None = Field(default=None, ge=1)
    keyword_rank: int | None = Field(default=None, ge=1)

    similarity_score: float | None = None
    keyword_score: float | None = Field(default=None, ge=0)
    rrf_score: float = Field(ge=0)


class EvidenceCollection(BaseModel):
    """Evidence assembled for a single retrieval operation."""

    items: list[EvidenceItem]
    returned: int = Field(ge=0)
