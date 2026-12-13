
import uuid
from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field, field_validator


class KnowledgeBaseCreate(BaseModel):
    """Request body for creating a knowledge base."""

    name: str = Field(min_length=1, max_length=255)
    description: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("Knowledge base name cannot be blank.")
        return value


class KnowledgeBaseUpdate(BaseModel):
    """Request body for partially updating a knowledge base."""

    name: str | None = Field(default=None, min_length=1, max_length=255)
    description: str | None = None

    @field_validator("name")
    @classmethod
    def validate_name(cls, value: str | None) -> str | None:
        if value is None:
            raise ValueError("Knowledge base name cannot be null.")

        value = value.strip()
        if not value:
            raise ValueError("Knowledge base name cannot be blank.")

        return value


class KnowledgeBaseResponse(BaseModel):
    """Public API representation of a knowledge base."""

    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    name: str
    description: str | None
    created_at: datetime
    updated_at: datetime


class KnowledgeBaseListResponse(BaseModel):
    """Paginated knowledge base collection."""

    items: list[KnowledgeBaseResponse]
    total: int = Field(ge=0)
    limit: int = Field(ge=1, le=100)
    offset: int = Field(ge=0)
