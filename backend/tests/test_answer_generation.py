
import json
import unittest
import uuid
from unittest.mock import patch

from app.llm.contracts import LLMGenerationResponse
from app.llm.errors import (
    LLMInvalidResponseError,
    LLMProviderUnavailableError,
)
from app.schemas.evidence import EvidenceCollection, EvidenceItem
from app.services.answer_generation import (
    AnswerGenerationError,
    _parse_generated_answer,
    generate_grounded_answer,
)


def make_evidence():
    item = EvidenceItem(
        citation_id="E1",
        chunk_id=uuid.UUID(int=1),
        document_id=uuid.UUID(int=1001),
        filename="security-handbook.pdf",
        chunk_index=0,
        text="Security controls protect enterprise data.",
        page_number=7,
        section_title="Security",
        semantic_rank=1,
        keyword_rank=1,
        similarity_score=0.91,
        keyword_score=0.08,
        rrf_score=0.03,
    )

    return EvidenceCollection(items=[item], returned=1)


def make_provider_response(content):
    return LLMGenerationResponse(
        provider="gemini",
        model="gemini-test",
        content=content,
        latency_ms=100,
    )


class TestParseGeneratedAnswer(unittest.TestCase):

    def setUp(self):
        self.evidence = make_evidence()

    def test_accepts_valid_grounded_answer(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data [E1].",
            "citations": ["E1"],
            "insufficient_evidence": False,
        })

        result = _parse_generated_answer(content, self.evidence)

        self.assertEqual(result.citations, ["E1"])
        self.assertFalse(result.insufficient_evidence)

    def test_rejects_invalid_json(self):
        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(
                "This is not JSON",
                self.evidence,
            )

    def test_rejects_unknown_citation_id(self):
        content = json.dumps({
            "answer": "This claim cites unavailable evidence [E99].",
            "citations": ["E99"],
            "insufficient_evidence": False,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_rejects_duplicate_citations(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data [E1].",
            "citations": ["E1", "E1"],
            "insufficient_evidence": False,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_rejects_supported_answer_without_citations(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data.",
            "citations": [],
            "insufficient_evidence": False,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_accepts_insufficient_evidence_without_citations(self):
        content = json.dumps({
            "answer": "The documents do not provide sufficient information.",
            "citations": [],
            "insufficient_evidence": True,
        })

        result = _parse_generated_answer(content, self.evidence)

        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.citations, [])

    def test_rejects_unexpected_json_fields(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data [E1].",
            "citations": ["E1"],
            "insufficient_evidence": False,
            "extra_field": "unexpected",
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_rejects_citation_in_list_missing_from_answer(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data.",
            "citations": ["E1"],
            "insufficient_evidence": False,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_rejects_citation_marker_missing_from_list(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data [E1].",
            "citations": [],
            "insufficient_evidence": True,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_rejects_unknown_marker_in_answer(self):
        content = json.dumps({
            "answer": "Security controls protect enterprise data [E99].",
            "citations": ["E1"],
            "insufficient_evidence": False,
        })

        with self.assertRaises(AnswerGenerationError):
            _parse_generated_answer(content, self.evidence)

    def test_accepts_partial_answer_with_verified_citation(self):
        content = json.dumps({
            "answer": (
                "Security controls protect enterprise data [E1]. "
                "The documents do not explain their implementation."
            ),
            "citations": ["E1"],
            "insufficient_evidence": True,
        })

        result = _parse_generated_answer(content, self.evidence)

        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.citations, ["E1"])


class TestGenerateGroundedAnswer(unittest.TestCase):

    @patch("app.services.answer_generation.GeminiProvider")
    @patch("app.services.answer_generation.get_settings")
    def test_empty_evidence_does_not_call_gemini(
        self,
        mock_settings,
        mock_provider,
    ):
        evidence = EvidenceCollection(items=[], returned=0)

        result = generate_grounded_answer(
            "What is the security policy?",
            evidence,
        )

        self.assertTrue(result.insufficient_evidence)
        self.assertEqual(result.citations, [])
        self.assertEqual(result.evidence_count, 0)

        mock_settings.assert_not_called()
        mock_provider.assert_not_called()

    @patch("app.services.answer_generation.GeminiProvider")
    @patch("app.services.answer_generation.get_settings")
    def test_generates_answer_with_verified_source_metadata(
        self,
        mock_settings,
        mock_provider,
    ):
        mock_settings.return_value.gemini_model = "gemini-test"

        mock_provider.return_value.generate.return_value = (
            make_provider_response(json.dumps({
                "answer": "Security controls protect enterprise data [E1].",
                "citations": ["E1"],
                "insufficient_evidence": False,
            }))
        )

        result = generate_grounded_answer(
            "What protects enterprise data?",
            make_evidence(),
        )

        self.assertEqual(
            result.answer,
            "Security controls protect enterprise data [E1].",
        )
        self.assertEqual(len(result.citations), 1)
        self.assertEqual(result.citations[0].citation_id, "E1")
        self.assertEqual(
            result.citations[0].filename,
            "security-handbook.pdf",
        )
        self.assertEqual(result.citations[0].page_number, 7)
        self.assertFalse(result.insufficient_evidence)

        mock_provider.return_value.generate.assert_called_once()

    @patch("app.services.answer_generation.GeminiProvider")
    @patch("app.services.answer_generation.get_settings")
    def test_invalid_model_output_becomes_provider_error(
        self,
        mock_settings,
        mock_provider,
    ):
        mock_settings.return_value.gemini_model = "gemini-test"

        mock_provider.return_value.generate.return_value = (
            make_provider_response("invalid JSON")
        )

        with self.assertRaises(LLMInvalidResponseError):
            generate_grounded_answer(
                "What protects enterprise data?",
                make_evidence(),
            )

    @patch("app.services.answer_generation.GeminiProvider")
    @patch("app.services.answer_generation.get_settings")
    def test_provider_errors_are_propagated(
        self,
        mock_settings,
        mock_provider,
    ):
        mock_settings.return_value.gemini_model = "gemini-test"

        mock_provider.return_value.generate.side_effect = (
            LLMProviderUnavailableError(
                "Provider unavailable",
                provider="gemini",
            )
        )

        with self.assertRaises(LLMProviderUnavailableError):
            generate_grounded_answer(
                "What protects enterprise data?",
                make_evidence(),
            )


if __name__ == "__main__":
    unittest.main()
