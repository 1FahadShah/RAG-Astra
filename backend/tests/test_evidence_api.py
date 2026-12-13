import unittest
import uuid
from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.services.hybrid_retrieval import HybridRetrievedChunk
from app.services.semantic_retrieval import RetrievalInputError


class TestEvidenceAPI(unittest.TestCase):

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
            keyword_rank=2,
            similarity_score=0.91,
            keyword_score=0.08,
            rrf_score=1 / 61 + 1 / 62,
        )

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_successful_evidence_retrieval(self, mock_retrieval):
        mock_retrieval.return_value = [
            self.sample_chunk(1),
            self.sample_chunk(2),
        ]

        response = self.client.post(
            "/api/v1/evidence",
            json={"query": "enterprise security"},
        )

        self.assertEqual(response.status_code, 200)

        payload = response.json()

        self.assertEqual(payload["returned"], 2)
        self.assertEqual(len(payload["items"]), 2)

        first_item = payload["items"][0]

        self.assertEqual(first_item["citation_id"], "E1")
        self.assertEqual(
            first_item["filename"],
            "security-handbook.pdf",
        )
        self.assertEqual(first_item["page_number"], 7)
        self.assertEqual(first_item["semantic_rank"], 1)
        self.assertEqual(first_item["keyword_rank"], 2)

        second_item = payload["items"][1]
        self.assertEqual(second_item["citation_id"], "E2")

        mock_retrieval.assert_called_once_with(
            db=self.db,
            query="enterprise security",
            limit=5,
            candidate_limit=None,
            rrf_k=60,
            knowledge_base_id=None,
        )

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_empty_retrieval_returns_empty_evidence(
        self,
        mock_retrieval,
    ):
        mock_retrieval.return_value = []

        response = self.client.post(
            "/api/v1/evidence",
            json={"query": "no matching evidence"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["items"], [])
        self.assertEqual(response.json()["returned"], 0)

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_custom_retrieval_settings_are_forwarded(
        self,
        mock_retrieval,
    ):
        mock_retrieval.return_value = []

        response = self.client.post(
            "/api/v1/evidence",
            json={
                "query": "enterprise security",
                "limit": 3,
                "candidate_limit": 7,
                "rrf_k": 40,
            },
        )

        self.assertEqual(response.status_code, 200)

        mock_retrieval.assert_called_once_with(
            db=self.db,
            query="enterprise security",
            limit=3,
            candidate_limit=7,
            rrf_k=40,
            knowledge_base_id=None,
        )

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_knowledge_base_id_is_forwarded(
        self,
        mock_retrieval,
    ):
        mock_retrieval.return_value = []

        knowledge_base_id = uuid.uuid4()

        self.db.query.return_value.filter.return_value.first.return_value = (
            MagicMock()
        )

        response = self.client.post(
            "/api/v1/evidence",
            json={
                "query": "enterprise security",
                "knowledge_base_id": str(knowledge_base_id),
            },
        )

        self.assertEqual(response.status_code, 200)

        mock_retrieval.assert_called_once_with(
            db=self.db,
            query="enterprise security",
            limit=5,
            candidate_limit=None,
            rrf_k=60,
            knowledge_base_id=knowledge_base_id,
        )

    def test_missing_knowledge_base_returns_404(self):
        self.db.query.return_value.filter.return_value.first.return_value = (
            None
        )

        with patch(
            "app.api.evidence.retrieve_hybrid_chunks"
        ) as mock_retrieval:
            response = self.client.post(
                "/api/v1/evidence",
                json={
                    "query": "enterprise security",
                    "knowledge_base_id": str(uuid.uuid4()),
                },
            )

        self.assertEqual(response.status_code, 404)
        self.assertEqual(
            response.json()["detail"],
            "Knowledge base not found.",
        )
        mock_retrieval.assert_not_called()

    def test_invalid_requests_return_422(self):
        invalid_payloads = [
            {},
            {"query": ""},
            {"query": "   "},
            {"query": "valid", "limit": 0},
            {"query": "valid", "limit": 101},
            {"query": "valid", "candidate_limit": 0},
            {"query": "valid", "candidate_limit": 101},
            {"query": "valid", "rrf_k": 0},
            {"query": "valid", "knowledge_base_id": "not-a-uuid"},
        ]

        for payload in invalid_payloads:
            with self.subTest(payload=payload):
                response = self.client.post(
                    "/api/v1/evidence",
                    json=payload,
                )

                self.assertEqual(response.status_code, 422)

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_retrieval_input_error_returns_422(
        self,
        mock_retrieval,
    ):
        mock_retrieval.side_effect = RetrievalInputError(
            "The search query must be non-empty."
        )

        response = self.client.post(
            "/api/v1/evidence",
            json={"query": "valid query"},
        )

        self.assertEqual(response.status_code, 422)
        self.assertIn("non-empty", response.json()["detail"])

    @patch("app.api.evidence.retrieve_hybrid_chunks")
    def test_unexpected_error_returns_safe_500(
        self,
        mock_retrieval,
    ):
        mock_retrieval.side_effect = RuntimeError("internal detail")

        response = self.client.post(
            "/api/v1/evidence",
            json={"query": "valid query"},
        )

        self.assertEqual(response.status_code, 500)
        self.assertEqual(
            response.json()["detail"],
            "An internal error occurred during evidence retrieval.",
        )
        self.assertNotIn("internal detail", response.text)


if __name__ == "__main__":
    unittest.main()