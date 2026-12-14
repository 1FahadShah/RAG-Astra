
from time import perf_counter

from google import genai
from google.genai import errors as genai_errors

from app.core.config import get_settings
from app.llm.contracts import (
    LLMGenerationRequest,
    LLMGenerationResponse,
    LLMTokenUsage,
)
from app.llm.errors import (
    LLMAuthenticationError,
    LLMInvalidResponseError,
    LLMProviderError,
    LLMProviderUnavailableError,
    LLMRateLimitError,
)


class GeminiProvider:
    """Gemini implementation of the RAG-Astra LLM interface."""

    PROVIDER_NAME = "gemini"

    def __init__(self, client: genai.Client | None = None) -> None:
        settings = get_settings()

        if client is None:
            if settings.gemini_api_key is None:
                raise LLMAuthenticationError(
                    "Gemini API key is not configured.",
                    provider=self.PROVIDER_NAME,
                )

            client = genai.Client(
                api_key=settings.gemini_api_key.get_secret_value()
            )

        self.client = client

    @staticmethod
    def _build_input(
        request: LLMGenerationRequest,
    ) -> tuple[str | None, list[dict]]:
        """Convert common messages into Gemini Interactions input."""

        system_messages: list[str] = []
        interaction_steps: list[dict] = []

        for message in request.messages:
            if message.role == "system":
                system_messages.append(message.content)

            elif message.role == "user":
                interaction_steps.append(
                    {
                        "type": "user_input",
                        "content": [
                            {
                                "type": "text",
                                "text": message.content,
                            }
                        ],
                    }
                )

            elif message.role == "assistant":
                interaction_steps.append(
                    {
                        "type": "model_output",
                        "content": [
                            {
                                "type": "text",
                                "text": message.content,
                            }
                        ],
                    }
                )

        system_instruction = (
            "\n\n".join(system_messages) if system_messages else None
        )

        if not interaction_steps:
            raise ValueError(
                "At least one user or assistant message is required."
            )

        return system_instruction, interaction_steps

    @staticmethod
    def _map_api_error(
        error: genai_errors.APIError,
    ) -> LLMProviderError:
        """Translate Google API errors into provider-independent errors."""

        status_code = getattr(error, "code", None)

        if status_code in (401, 403):
            return LLMAuthenticationError(
                "Gemini rejected the API credentials or access.",
                provider="gemini",
            )

        if status_code == 429:
            return LLMRateLimitError(
                "Gemini rate limit or quota exceeded.",
                provider="gemini",
            )

        if status_code == 408:
            return LLMProviderUnavailableError(
                "Gemini request timed out.",
                provider="gemini",
            )

        if isinstance(status_code, int) and status_code >= 500:
            return LLMProviderUnavailableError(
                "Gemini service is temporarily unavailable.",
                provider="gemini",
            )

        return LLMProviderError(
            "Gemini rejected the generation request.",
            provider="gemini",
            retryable=False,
        )

    def generate(
        self,
        request: LLMGenerationRequest,
    ) -> LLMGenerationResponse:
        """Generate a response using the Gemini Interactions API."""

        system_instruction, interaction_input = self._build_input(request)

        generation_config = {
            "temperature": request.temperature,
            "max_output_tokens": request.max_output_tokens,
        }

        started_at = perf_counter()

        try:
            interaction = self.client.interactions.create(
                model=request.model,
                input=interaction_input,
                system_instruction=system_instruction,
                generation_config=generation_config,
                stream=False,
                store=False,
                timeout=request.timeout_seconds,
            )

        except genai_errors.APIError as error:
            raise self._map_api_error(error) from error

        except TimeoutError as error:
            raise LLMProviderUnavailableError(
                "Gemini request timed out.",
                provider=self.PROVIDER_NAME,
            ) from error

        latency_ms = (perf_counter() - started_at) * 1000

        status = getattr(interaction, "status", None)
        status_value = getattr(status, "value", status)

        if str(status_value).lower() != "completed":
            raise LLMInvalidResponseError(
                f"Gemini interaction did not complete successfully: {status_value}",
                provider=self.PROVIDER_NAME,
            )

        content = getattr(interaction, "output_text", None)

        if not isinstance(content, str) or not content.strip():
            raise LLMInvalidResponseError(
                "Gemini returned an empty or invalid text response.",
                provider=self.PROVIDER_NAME,
            )

        provider_usage = getattr(interaction, "usage", None)

        usage = None

        if provider_usage is not None:
            usage = LLMTokenUsage(
                input_tokens=getattr(
                    provider_usage,
                    "total_input_tokens",
                    None,
                ),
                output_tokens=getattr(
                    provider_usage,
                    "total_output_tokens",
                    None,
                ),
                total_tokens=getattr(
                    provider_usage,
                    "total_tokens",
                    None,
                ),
            )

        return LLMGenerationResponse(
            provider=self.PROVIDER_NAME,
            model=request.model,
            content=content,
            finish_reason=None,
            usage=usage,
            latency_ms=latency_ms,
            request_id=getattr(interaction, "id", None),
        )
