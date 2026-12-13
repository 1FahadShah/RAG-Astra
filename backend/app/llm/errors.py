class LLMProviderError(Exception):
    """Base exception for LLM provider failures."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retryable: bool = False,
    ):
        super().__init__(message)
        self.provider = provider
        self.retryable = retryable


class LLMAuthenticationError(LLMProviderError):
    """Invalid provider credentials."""


class LLMRateLimitError(LLMProviderError):
    """Provider rate limit or quota exceeded."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        retry_after_seconds: float | None = None,
    ):
        super().__init__(
            message,
            provider=provider,
            retryable=True,
        )
        self.retry_after_seconds = retry_after_seconds


class LLMProviderUnavailableError(LLMProviderError):
    """Provider temporarily unavailable."""

    def __init__(self, message: str, *, provider: str):
        super().__init__(
            message,
            provider=provider,
            retryable=True,
        )


class LLMInvalidResponseError(LLMProviderError):
    """Provider returned an invalid response."""