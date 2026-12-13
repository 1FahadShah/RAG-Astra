from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class LLMMessage(BaseModel):
    """A standard chat message."""

    role: Literal["system", "user", "assistant"]
    content: str = Field(min_length=1)


class LLMGenerationRequest(BaseModel):
    """Common generation request for supported providers."""

    model_config = ConfigDict(extra="forbid")

    model: str = Field(min_length=1)
    messages: list[LLMMessage] = Field(min_length=1)

    temperature: float = Field(default=0.2, ge=0.0, le=2.0)
    max_output_tokens: int = Field(default=2048, gt=0)
    timeout_seconds: float = Field(default=60.0, gt=0, le=300)


class LLMTokenUsage(BaseModel):
    """Normalized token usage."""

    input_tokens: int | None = Field(default=None, ge=0)
    output_tokens: int | None = Field(default=None, ge=0)
    total_tokens: int | None = Field(default=None, ge=0)


class LLMGenerationResponse(BaseModel):
    """Common response returned by supported providers."""

    model_config = ConfigDict(extra="forbid")

    provider: str
    model: str
    content: str

    finish_reason: str | None = None
    usage: LLMTokenUsage | None = None

    latency_ms: float = Field(ge=0)
    request_id: str | None = None