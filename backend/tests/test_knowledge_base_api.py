
import unittest
import uuid
from datetime import datetime, timezone
from unittest.mock import MagicMock

from fastapi.testclient import TestClient

from app.db.session import get_db
from app.main import app
from app.models.knowledge_base import KnowledgeBase


class TestKnowledgeBaseAPI(unittest.TestCase):
    def setUp(self):
        self.now = datetime.now(timezone.utc)

        self.knowledge_base = KnowledgeBase(
            id=uuid.uuid4(),
            name="Research",
            description="Research documents",
            created_at=self.now,
            updated_at=self.now,
        )

        self.db = MagicMock()

        def add(instance):
            if instance.id is None:
                instance.id = uuid.uuid4()
            if instance.created_at is None:
                instance.created_at = self.now
            if instance.updated_at is None:
                instance.updated_at = self.now

        self.db.add.side_effect = add

        def refresh(instance):
            if instance.created_at is None:
                instance.created_at = self.now
            if instance.updated_at is None:
                instance.updated_at = self.now

        self.db.refresh.side_effect = refresh

        def override_get_db():
            yield self.db

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app)

    def tearDown(self):
        self.client.close()
        app.dependency_overrides.pop(get_db, None)

    def configure_knowledge_base_query(self, result):
        query = MagicMock()
        query.filter.return_value = query
        query.first.return_value = result
        self.db.query.return_value = query
        return query

    def test_create_knowledge_base(self):
        response = self.client.post(
            "/api/v1/knowledge-bases",
            json={
                "name": "  Research  ",
                "description": "Research documents",
            },
        )

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.json()["name"], "Research")
        self.assertEqual(
            response.json()["description"],
            "Research documents",
        )
        self.db.add.assert_called_once()
        self.db.commit.assert_called_once()

    def test_create_rejects_blank_name(self):
        response = self.client.post(
            "/api/v1/knowledge-bases",
            json={"name": "   "},
        )

        self.assertEqual(response.status_code, 422)
        self.db.add.assert_not_called()

    def test_create_rejects_name_above_maximum(self):
        response = self.client.post(
            "/api/v1/knowledge-bases",
            json={"name": "A" * 256},
        )

        self.assertEqual(response.status_code, 422)

    def test_list_knowledge_bases(self):
        query = MagicMock()
        query.count.return_value = 1
        query.order_by.return_value = query
        query.offset.return_value = query
        query.limit.return_value = query
        query.all.return_value = [self.knowledge_base]
        self.db.query.return_value = query

        response = self.client.get("/api/v1/knowledge-bases")

        self.assertEqual(response.status_code, 200)
        data = response.json()

        self.assertEqual(data["total"], 1)
        self.assertEqual(data["limit"], 20)
        self.assertEqual(data["offset"], 0)
        self.assertEqual(len(data["items"]), 1)
        self.assertEqual(data["items"][0]["name"], "Research")

    def test_list_supports_pagination(self):
        query = MagicMock()
        query.count.return_value = 0
        query.order_by.return_value = query
        query.offset.return_value = query
        query.limit.return_value = query
        query.all.return_value = []
        self.db.query.return_value = query

        response = self.client.get(
            "/api/v1/knowledge-bases",
            params={"limit": 10, "offset": 20},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["limit"], 10)
        self.assertEqual(response.json()["offset"], 20)
        query.offset.assert_called_once_with(20)
        query.limit.assert_called_once_with(10)

    def test_list_rejects_invalid_pagination(self):
        response = self.client.get(
            "/api/v1/knowledge-bases",
            params={"limit": 101},
        )

        self.assertEqual(response.status_code, 422)

    def test_get_knowledge_base(self):
        self.configure_knowledge_base_query(self.knowledge_base)

        response = self.client.get(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}"
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "Research")

    def test_get_missing_knowledge_base_returns_404(self):
        self.configure_knowledge_base_query(None)

        response = self.client.get(
            f"/api/v1/knowledge-bases/{uuid.uuid4()}"
        )

        self.assertEqual(response.status_code, 404)

    def test_update_knowledge_base(self):
        self.configure_knowledge_base_query(self.knowledge_base)

        response = self.client.patch(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}",
            json={"name": "Updated Research"},
        )

        self.assertEqual(response.status_code, 200)
        self.assertEqual(response.json()["name"], "Updated Research")
        self.db.commit.assert_called_once()

    def test_update_rejects_empty_payload(self):
        self.configure_knowledge_base_query(self.knowledge_base)

        response = self.client.patch(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}",
            json={},
        )

        self.assertEqual(response.status_code, 422)
        self.db.commit.assert_not_called()

    def test_update_rejects_blank_name(self):
        self.configure_knowledge_base_query(self.knowledge_base)

        response = self.client.patch(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}",
            json={"name": "   "},
        )

        self.assertEqual(response.status_code, 422)

    def test_update_rejects_null_name(self):
        response = self.client.patch(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}",
            json={"name": None},
        )

        self.assertEqual(response.status_code, 422)
        self.db.commit.assert_not_called()

    def test_update_missing_knowledge_base_returns_404(self):
        self.configure_knowledge_base_query(None)

        response = self.client.patch(
            f"/api/v1/knowledge-bases/{uuid.uuid4()}",
            json={"name": "Updated"},
        )

        self.assertEqual(response.status_code, 404)

    def test_delete_empty_knowledge_base(self):
        knowledge_base_query = MagicMock()
        knowledge_base_query.filter.return_value = knowledge_base_query
        knowledge_base_query.first.return_value = self.knowledge_base

        document_query = MagicMock()
        document_query.filter.return_value = document_query
        document_query.count.return_value = 0

        self.db.query.side_effect = [
            knowledge_base_query,
            document_query,
        ]

        response = self.client.delete(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}"
        )

        self.assertEqual(response.status_code, 204)
        self.db.delete.assert_called_once_with(self.knowledge_base)
        self.db.commit.assert_called_once()

    def test_delete_knowledge_base_with_documents_returns_409(self):
        knowledge_base_query = MagicMock()
        knowledge_base_query.filter.return_value = knowledge_base_query
        knowledge_base_query.first.return_value = self.knowledge_base

        document_query = MagicMock()
        document_query.filter.return_value = document_query
        document_query.count.return_value = 1

        self.db.query.side_effect = [
            knowledge_base_query,
            document_query,
        ]

        response = self.client.delete(
            f"/api/v1/knowledge-bases/{self.knowledge_base.id}"
        )

        self.assertEqual(response.status_code, 409)
        self.db.delete.assert_not_called()
        self.db.commit.assert_not_called()

    def test_delete_missing_knowledge_base_returns_404(self):
        self.configure_knowledge_base_query(None)

        response = self.client.delete(
            f"/api/v1/knowledge-bases/{uuid.uuid4()}"
        )

        self.assertEqual(response.status_code, 404)
        self.db.delete.assert_not_called()


if __name__ == "__main__":
    unittest.main()
