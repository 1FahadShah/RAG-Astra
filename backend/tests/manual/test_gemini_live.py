
from app.core.config import get_settings
from app.llm.contracts import LLMGenerationRequest, LLMMessage
from app.llm.gemini import GeminiProvider


def main():
    settings = get_settings()

    if settings.gemini_api_key is None:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    provider = GeminiProvider()

    request = LLMGenerationRequest(
        model=settings.gemini_model,
        messages=[
            LLMMessage(
                role="user",
                content=(
                    "In exactly two sentences, explain what "
                    "retrieval-augmented generation (RAG) is."
                ),
            )
        ],
        temperature=0.2,
        max_output_tokens=150,
        timeout_seconds=60,
    )

    response = provider.generate(request)

    print("\n===== GEMINI LIVE TEST =====")
    print("Provider:", response.provider)
    print("Model:", response.model)
    print("Response:", response.content)
    print("Latency (ms):", round(response.latency_ms, 2))
    print("Request ID:", response.request_id)

    if response.usage:
        print("Input tokens:", response.usage.input_tokens)
        print("Output tokens:", response.usage.output_tokens)
        print("Total tokens:", response.usage.total_tokens)


if __name__ == "__main__":
    main()
