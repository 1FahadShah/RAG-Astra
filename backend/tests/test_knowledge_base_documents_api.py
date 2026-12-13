
import tempfile
import unittest
import uuid
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, MagicMock, patch

from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.models.document import Document
from app.models.knowledge_base import KnowledgeBase


class TestKnowledgeBaseDocumentsAPI(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.storage_path = Path(self.temp_dir.name)
        self.now = datetime.now(timezone.utc)

        self.knowledge_base = KnowledgeBase(
            id=uuid.uuid4(),
            name="Research",
            description="Research documents",
            created_at=self.now,
            updated_at=self.now,
        )

        self.second_knowledge_base = KnowledgeBase(
            id=uuid.uuid4(),
            name="Engineering",
            description="Engineering documents",
            created_at=self.now,
            updated_at=self.now,
        )

        self.db = MagicMock()

        def populate_generated_fields(document):
            if document.id is None:
                document.id = uuid.uuid4()
            if document.created_at is None:
                document.created_at = self.now
            if document.updated_at is None:
                document.updated_at = self.now

        self.db.refresh.side_effect = populate_generated_fields

        def override_get_db():
            yield self.db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

        self.stored_upload = SimpleNamespace(
            original_filename="report.pdf",
            content_type="application/pdf",
            file_size_bytes=9,
            checksum_sha256="a" * 64,
            storage_key="test/report.pdf",
        )

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(get_db, None)
        self.temp_dir.cleanup()

    def make_query(self, first_result=None):
        query = MagicMock()
        query.filter.return_value = query
        query.first.return_value = first_result
        return query

    def configure_upload_queries(self, knowledge_base=None, duplicate=None):
        kb_query = self.make_query(knowledge_base)
        document_query = self.make_query(duplicate)

        self.db.query.side_effect = [kb_query, document_query]

        return kb_query, document_query

    def upload_to_knowledge_base(self, knowledge_base_id):
        return self.client.post(
            f"/api/v1/knowledge-bases/{knowledge_base_id}/documents",
            files={
                "file": (
                    "report.pdf",
                    b"%PDF-1.4\n",
                    "application/pdf",
                )
            },
        )

    @patch("app.api.documents.delete_stored_document")
    @patch("app.api.documents.store_upload", new_callable=AsyncMock)
    def test_upload_document_to_knowledge_base(
        self,
        mock_store_upload,
        mock_delete,
    ):
        mock_store_upload.return_value = self.stored_upload

        self.configure_upload_queries(
            knowledge_base=self.knowledge_base,
            duplicate=None,
        )

        response = self.upload_to_knowledge_base(
            self.knowledge_base.id
        )

        self.assertEqual(response.status_code, 201)

        data = response.json()
        self.assertEqual(
            data["knowledge_base_id"],
            str(self.knowledge_base.id),
        )
        self.assertEqual(data["filename"], "report.pdf")
        self.assertEqual(data["status"], "pending")

        stored_document = self.db.add.call_args.args[0]

        self.assertEqual(
            stored_document.knowledge_base_id,
            self.knowledge_base.id,
        )
        self.db.commit.assert_called_once()
        self.db.refresh.assert_called_once()
        mock_store_upload.assert_awaited_once()
        mock_delete.assert_not_called()

    @patch("app.api.documents.store_upload", new_callable=AsyncMock)
    def test_missing_knowledge_base_returns_404_before_storage(
        self,
        mock_store_upload,
    ):
        self.db.query.return_value = self.make_query(None)

        response = self.upload_to_knowledge_base(uuid.uuid4())

        self.assertEqual(response.status_code, 404)
        mock_store_upload.assert_not_awaited()
        self.db.add.assert_not_called()
        self.db.commit.assert_not_called()

    @patch("app.api.documents.delete_stored_document")
    @patch("app.api.documents.store_upload", new_callable=AsyncMock)
    def test_duplicate_upload_in_same_knowledge_base_returns_409(
        self,
        mock_store_upload,
        mock_delete,
    ):
        mock_store_upload.return_value = self.stored_upload

        self.configure_upload_queries(
            knowledge_base=self.knowledge_base,
            duplicate=object(),
        )

        response = self.upload_to_knowledge_base(
            self.knowledge_base.id
        )

        self.assertEqual(response.status_code, 409)
        self.db.add.assert_not_called()
        self.db.commit.assert_not_called()
        mock_delete.assert_called_once_with(
            self.stored_upload.storage_key
        )

    @patch("app.api.documents.delete_stored_document")
    @patch("app.api.documents.store_upload", new_callable=AsyncMock)
    def test_same_checksum_is_allowed_in_different_knowledge_bases(
        self,
        mock_store_upload,
        mock_delete,
    ):
        mock_store_upload.return_value = self.stored_upload

        self.configure_upload_queries(
            knowledge_base=self.knowledge_base,
            duplicate=None,
        )

        first_response = self.upload_to_knowledge_base(
            self.knowledge_base.id
        )

        self.assertEqual(first_response.status_code, 201)

        self.db.reset_mock()

        self.configure_upload_queries(
            knowledge_base=self.second_knowledge_base,
            duplicate=None,
        )

        second_response = self.upload_to_knowledge_base(
            self.second_knowledge_base.id
        )

        self.assertEqual(second_response.status_code, 201)
        self.assertEqual(
            second_response.json()["knowledge_base_id"],
            str(self.second_knowledge_base.id),
        )
        self.assertEqual(mock_store_upload.await_count, 2)
        mock_delete.assert_not_called()

    def test_list_documents_in_knowledge_base(self):
        document = Document(
            id=uuid.uuid4(),
            knowledge_base_id=self.knowledge_base.id,
            filename="report.pdf",
            content_type="application/pdf",
            file_size_bytes=100,
            checksum_sha256="b" * 64,
            storage_key="internal/report.pdf",
            status="pending",
            created_at=self.now,
            updated_at=self.now,
        )

        kb_query = self.make_query(self.knowledge_base)

        document_query = MagicMock()
        document_query.filter.return_value = document_query
        document_query.count.return_value = 1
        document_query.order_by.return_value = document_query
        document_query.offset.return_value = document_query
        document_query.limit.return_value = document_query
        document_query.all.return_value = [document]

        self.db.query.side_effect = [
            kb_query,
            document_query,
        ]

        response = self.client.get(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}/documents"
        )

        self.assertEqual(response.status_code, 200)

        data = response.json()
        self.assertEqual(data["total"], 1)
        self.assertEqual(len(data["items"]), 1)
        self.assertEqual(data["items"][0]["filename"], "report.pdf")
        self.assertEqual(
            data["items"][0]["knowledge_base_id"],
            str(self.knowledge_base.id),
        )
        self.assertNotIn("storage_key", data["items"][0])

        document_query.offset.assert_called_once_with(0)
        document_query.limit.assert_called_once_with(20)

    def test_list_documents_supports_pagination(self):
        kb_query = self.make_query(self.knowledge_base)

        document_query = MagicMock()
        document_query.filter.return_value = document_query
        document_query.count.return_value = 0
        document_query.order_by.return_value = document_query
        document_query.offset.return_value = document_query
        document_query.limit.return_value = document_query
        document_query.all.return_value = []

        self.db.query.side_effect = [
            kb_query,
            document_query,
        ]

        response = self.client.get(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}/documents",
            params={"limit": 10, "offset": 20},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["limit"], 10)
        self.assertEqual(response.json()["offset"], 20)

        document_query.offset.assert_called_once_with(20)
        document_query.limit.assert_called_once_with(10)

    def test_list_documents_for_missing_knowledge_base_returns_404(self):
        self.db.query.return_value = self.make_query(None)

        response = self.client.get(
            f"/api/v1/knowledge-bases/{uuid.uuid4()}/documents"
        )

        self.assertEqual(response.status_code, 404)
        self.db.query.assert_called_once_with(KnowledgeBase)


if __name__ == "__main__":
    unittest.main()
