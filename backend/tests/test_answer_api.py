
import unittest
import uuid
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.db.session import get_db
from app.llm.errors import LLMProviderError
from app.main import app
from app.schemas.answer import AnswerCitation, AnswerResponse
from app.services.hybrid_retrieval import HybridRetrievedChunk
from app.services.semantic_retrieval import RetrievalInputError


class TestAnswerAPI(unittest.TestCase):

    def setUp(self):
        self.db = MagicMock()

        def override_get_db():
            yield self.db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(get_db, None)

    @staticmethod
    def sample_chunk(number=1):
        return HybridRetrievedChunk(
            chunk_id=uuid.UUID(int=number),
            document_id=uuid.UUID(int=number + 1000),
            filename="security-handbook.pdf",
            chunk_index=number - 1,
            text="Security controls protect enterprise data.",
            page_number=7,
            section_title="Security",
            semantic_rank=1,
            keyword_rank=1,
            similarity_score=0.91,
            keyword_score=0.08,
            rrf_score=0.03,
        )

    @staticmethod
    def sample_answer():
        return AnswerResponse(
            query="What protects enterprise data?",
            answer="Security controls protect enterprise data [E1].",
            citations=[
                AnswerCitation(
                    citation_id="E1",
                    chunk_id=uuid.UUID(int=1),
                    document_id=uuid.UUID(int=1001),
                    filename="security-handbook.pdf",
                    page_number=7,
                    section_title="Security",
                )
            ],
            insufficient_evidence=False,
            evidence_count=1,
        )

    @patch("app.api.answers.generate_grounded_answer")
    @patch("app.api.answers.retrieve_hybrid_chunks")
    def test_successful_answer_generation(
        self,
        mock_retrieval,
        mock_generation,
    ):
        mock_retrieval.return_value = [self.sample_chunk()]
        mock_generation.return_value = self.sample_answer()

        response = self.client.post(
            "/api/v1/answer",
            json={"query": "What protects enterprise data?"},
        )

        self.assertEqual(response.status_code, 200)

        payload = response.json()

        self.assertEqual(payload["query"], "What protects enterprise data?")
        self.assertIn("[E1]", payload["answer"])
        self.assertEqual(payload["evidence_count"], 1)
        self.assertFalse(payload["insufficient_evidence"])
        self.assertEqual(payload["citations"][0]["citation_id"], "E1")
        self.assertEqual(
            payload["citations"][0]["filename"],
            "security-handbook.pdf",
        )

        mock_retrieval.assert_called_once_with(
            db=self.db,
            query="What protects enterprise data?",
            limit=5,
            candidate_limit=None,
            rrf_k=60,
            knowledge_base_id=None,
        )

        mock_generation.assert_called_once()

    @patch("app.api.answers.generate_grounded_answer")
    @patch("app.api.answers.retrieve_hybrid_chunks")
    def test_empty_retrieval_returns_answer_response(
        self,
        mock_retrieval,
        mock_generation,
    ):
        mock_retrieval.return_value = []

        mock_generation.return_value = AnswerResponse(
            query="Unknown question",
            answer="The available documents do not provide sufficient information.",
            citations=[],
            insufficient_evidence=True,
            evidence_count=0,
        )

        response = self.client.post(
            "/api/v1/answer",
            json={"query": "Unknown question"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertTrue(response.json()["insufficient_evidence"])
        self.assertEqual(response.json()["citations"], [])
        self.assertEqual(response.json()["evidence_count"], 0)

        mock_generation.assert_called_once()

    @patch("app.api.answers.retrieve_hybrid_chunks")
    def test_retrieval_input_error_returns_422(
        self,
        mock_retrieval,
    ):
        mock_retrieval.side_effect = RetrievalInputError(
            "Invalid retrieval input."
        )

        response = self.client.post(
            "/api/v1/answer",
            json={"query": "Security policy"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertEqual(
            response.json()["detail"],
            "Invalid retrieval input.",
        )

    @patch("app.api.answers.retrieve_hybrid_chunks")
    def test_llm_provider_error_returns_502(
        self,
        mock_retrieval,
    ):
        mock_retrieval.return_value = [self.sample_chunk()]

        with patch(
            "app.api.answers.generate_grounded_answer",
            side_effect=LLMProviderError(
                "Provider failed.",
                provider="gemini",
            ),
        ):
            response = self.client.post(
                "/api/v1/answer",
                json={"query": "Security policy"},
            )

        self.assertEqual(response.status_code, 502)
        self.assertIn(
            "answer generation provider",
            response.json()["detail"].lower(),
        )

    def test_invalid_request_returns_422(self):
        response = self.client.post(
            "/api/v1/answer",
            json={"query": ""},
        )

        self.assertEqual(response.status_code, 422)

    @patch("app.api.answers.retrieve_hybrid_chunks")
    def test_missing_knowledge_base_returns_404(
        self,
        mock_retrieval,
    ):
        self.db.query.return_value.filter.return_value.first.return_value = None

        response = self.client.post(
            "/api/v1/answer",
            json={
                "query": "Security policy",
                "knowledge_base_id": str(uuid.UUID(int=5000)),
            },
        )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Knowledge base not found.",
        )

        mock_retrieval.assert_not_called()


if __name__ == "__main__":
    unittest.main()
