
import json
import re

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from app.core.config import get_settings
from app.llm.contracts import (
    LLMGenerationRequest,
    LLMMessage,
)
from app.llm.errors import (
    LLMInvalidResponseError,
    LLMProviderError,
)
from app.llm.gemini import GeminiProvider
from app.schemas.answer import AnswerCitation, AnswerResponse
from app.schemas.evidence import EvidenceCollection
from app.services.prompt_builder import build_answer_prompt


CITATION_MARKER_PATTERN = re.compile(r"\[(E[1-9]\d*)\]")


class GeneratedAnswer(BaseModel):
    """Strict structure expected from the language model."""

    model_config = ConfigDict(extra="forbid")

    answer: str = Field(min_length=1)
    citations: list[str]
    insufficient_evidence: bool


class AnswerGenerationError(Exception):
    """Raised when generated output cannot be safely validated."""


def _parse_generated_answer(
    content: str,
    evidence: EvidenceCollection,
) -> GeneratedAnswer:
    """Parse model JSON and verify citations against retrieved evidence."""

    try:
        payload = json.loads(content)
        generated = GeneratedAnswer.model_validate(payload)

    except (json.JSONDecodeError, ValidationError) as exc:
        raise AnswerGenerationError(
            "The answer provider returned an invalid response."
        ) from exc

    available_ids = {
        item.citation_id for item in evidence.items
    }

    if len(generated.citations) != len(set(generated.citations)):
        raise AnswerGenerationError(
            "The answer provider returned duplicate citations."
        )

    unknown_ids = set(generated.citations) - available_ids

    if unknown_ids:
        raise AnswerGenerationError(
            "The answer provider referenced unavailable evidence."
        )

    answer_markers = set(
        CITATION_MARKER_PATTERN.findall(generated.answer)
    )
    declared_citations = set(generated.citations)

    if answer_markers != declared_citations:
        raise AnswerGenerationError(
            "The answer text and citation list are inconsistent."
        )

    if not generated.insufficient_evidence and not generated.citations:
        raise AnswerGenerationError(
            "A supported answer must include at least one citation."
        )

    return generated


def generate_grounded_answer(
    query: str,
    evidence: EvidenceCollection,
) -> AnswerResponse:
    """Generate an answer grounded exclusively in retrieved evidence."""

    if not evidence.items:
        return AnswerResponse(
            query=query,
            answer=(
                "The available documents do not provide sufficient "
                "information to answer this question."
            ),
            citations=[],
            insufficient_evidence=True,
            evidence_count=0,
        )

    prompts = build_answer_prompt(query, evidence)
    settings = get_settings()

    provider = GeminiProvider()

    generation_request = LLMGenerationRequest(
        model=settings.gemini_model,
        messages=[
            LLMMessage(
                role="system",
                content=prompts["system"],
            ),
            LLMMessage(
                role="user",
                content=prompts["user"],
            ),
        ],
        temperature=0.1,
        max_output_tokens=1200,
        timeout_seconds=60,
    )

    try:
        provider_response = provider.generate(generation_request)

    except LLMProviderError:
        raise

    try:
        generated = _parse_generated_answer(
            provider_response.content,
            evidence,
        )

    except AnswerGenerationError as exc:
        raise LLMInvalidResponseError(
            str(exc),
            provider=provider_response.provider,
        ) from exc

    evidence_by_id = {
        item.citation_id: item
        for item in evidence.items
    }

    verified_citations = [
        AnswerCitation(
            citation_id=citation_id,
            chunk_id=evidence_by_id[citation_id].chunk_id,
            document_id=evidence_by_id[citation_id].document_id,
            filename=evidence_by_id[citation_id].filename,
            page_number=evidence_by_id[citation_id].page_number,
            section_title=evidence_by_id[citation_id].section_title,
        )
        for citation_id in generated.citations
    ]

    return AnswerResponse(
        query=query,
        answer=generated.answer,
        citations=verified_citations,
        insufficient_evidence=generated.insufficient_evidence,
        evidence_count=evidence.returned,
    )
