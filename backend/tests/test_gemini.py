
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from app.llm.contracts import LLMGenerationRequest, LLMMessage
from app.llm.errors import (
    LLMAuthenticationError,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)
from app.llm.gemini import GeminiProvider


@pytest.fixture
def generation_request():
    return LLMGenerationRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            LLMMessage(role="system", content="You are a helpful assistant."),
            LLMMessage(role="user", content="What is RAG?"),
        ],
        temperature=0.2,
        max_output_tokens=512,
        timeout_seconds=30,
    )


@pytest.fixture
def mock_client():
    return MagicMock()


@pytest.fixture
def provider(mock_client):
    return GeminiProvider(client=mock_client)


def make_interaction(
    *,
    status="completed",
    output_text="RAG stands for Retrieval-Augmented Generation.",
    usage=None,
    interaction_id="test-interaction-123",
):
    return SimpleNamespace(
        status=status,
        output_text=output_text,
        usage=usage,
        id=interaction_id,
    )


def make_api_error(status_code):
    return genai_errors.APIError(
        code=status_code,
        response_json={
            "error": {
                "code": status_code,
                "message": "Mock Gemini API error",
                "status": "ERROR",
            }
        },
    )


def test_build_input_converts_system_and_user_messages():
    request = LLMGenerationRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            LLMMessage(role="system", content="System instruction"),
            LLMMessage(role="user", content="First question"),
            LLMMessage(role="assistant", content="Previous answer"),
            LLMMessage(role="user", content="Follow-up question"),
        ],
    )

    system_instruction, interaction_input = GeminiProvider._build_input(
        request
    )

    assert system_instruction == "System instruction"
    assert len(interaction_input) == 3

    assert interaction_input[0]["type"] == "user_input"
    assert interaction_input[0]["content"][0]["text"] == "First question"

    assert interaction_input[1]["type"] == "model_output"
    assert interaction_input[1]["content"][0]["text"] == "Previous answer"

    assert interaction_input[2]["type"] == "user_input"
    assert interaction_input[2]["content"][0]["text"] == "Follow-up question"


def test_build_input_combines_multiple_system_messages():
    request = LLMGenerationRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            LLMMessage(role="system", content="First instruction"),
            LLMMessage(role="system", content="Second instruction"),
            LLMMessage(role="user", content="Hello"),
        ],
    )

    system_instruction, interaction_input = GeminiProvider._build_input(
        request
    )

    assert system_instruction == "First instruction\n\nSecond instruction"
    assert len(interaction_input) == 1


def test_build_input_rejects_requests_without_conversation_messages():
    request = LLMGenerationRequest(
        model="gemini-3.5-flash-lite",
        messages=[
            LLMMessage(role="system", content="Only a system instruction"),
        ],
    )

    with pytest.raises(ValueError):
        GeminiProvider._build_input(request)


def test_generate_returns_normalized_response(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.return_value = make_interaction(
        usage=SimpleNamespace(
            total_input_tokens=100,
            total_output_tokens=50,
            total_tokens=150,
        )
    )

    response = provider.generate(generation_request)

    assert response.provider == "gemini"
    assert response.model == "gemini-3.5-flash-lite"
    assert response.content == "RAG stands for Retrieval-Augmented Generation."
    assert response.usage.input_tokens == 100
    assert response.usage.output_tokens == 50
    assert response.usage.total_tokens == 150
    assert response.request_id == "test-interaction-123"
    assert response.latency_ms >= 0


def test_generate_sends_correct_request_parameters(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.return_value = make_interaction()

    provider.generate(generation_request)

    mock_client.interactions.create.assert_called_once()

    kwargs = mock_client.interactions.create.call_args.kwargs

    assert kwargs["model"] == generation_request.model
    assert kwargs["temperature"] == generation_request.temperature if False else kwargs["generation_config"]["temperature"] == generation_request.temperature
    assert kwargs["generation_config"]["max_output_tokens"] == 512
    assert kwargs["stream"] is False
    assert kwargs["store"] is False
    assert kwargs["timeout"] == 30


def test_generate_rejects_incomplete_interaction(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.return_value = make_interaction(
        status="incomplete"
    )

    with pytest.raises(LLMInvalidResponseError):
        provider.generate(generation_request)


def test_generate_rejects_empty_output(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.return_value = make_interaction(
        output_text="   "
    )

    with pytest.raises(LLMInvalidResponseError):
        provider.generate(generation_request)


def test_generate_handles_missing_usage(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.return_value = make_interaction(
        usage=None
    )

    response = provider.generate(generation_request)

    assert response.usage is None


@pytest.mark.parametrize(
    ("status_code", "expected_exception"),
    [
        (401, LLMAuthenticationError),
        (403, LLMAuthenticationError),
        (429, LLMRateLimitError),
        (408, LLMProviderUnavailableError),
        (500, LLMProviderUnavailableError),
        (503, LLMProviderUnavailableError),
        (400, LLMProviderError),
    ],
)
def test_generate_maps_api_errors(
    provider,
    mock_client,
    generation_request,
    status_code,
    expected_exception,
):
    mock_client.interactions.create.side_effect = make_api_error(
        status_code
    )

    with pytest.raises(expected_exception):
        provider.generate(generation_request)


def test_generate_handles_timeout(
    provider,
    mock_client,
    generation_request,
):
    mock_client.interactions.create.side_effect = TimeoutError(
        "Request timed out"
    )

    with pytest.raises(LLMProviderUnavailableError):
        provider.generate(generation_request)
