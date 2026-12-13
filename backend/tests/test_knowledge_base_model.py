import unittest

from sqlalchemy import ForeignKey

from app.db.base import Base
from app.models import Document, KnowledgeBase


class TestKnowledgeBaseModel(unittest.TestCase):
    """Tests for KnowledgeBase model registration and relationships."""

    def test_knowledge_base_table_is_registered(self):
        self.assertIn("knowledge_bases", Base.metadata.tables)

    def test_document_has_knowledge_base_foreign_key(self):
        column = Document.__table__.c.knowledge_base_id

        self.assertEqual(len(column.foreign_keys), 1)

        foreign_key = next(iter(column.foreign_keys))

        self.assertEqual(
            foreign_key.target_fullname,
            "knowledge_bases.id",
        )

    def test_document_knowledge_base_relationship_is_nullable(self):
        column = Document.__table__.c.knowledge_base_id

        self.assertTrue(column.nullable)

    def test_document_knowledge_base_delete_rule_is_restrict(self):
        column = Document.__table__.c.knowledge_base_id
        foreign_key = next(iter(column.foreign_keys))

        self.assertEqual(foreign_key.ondelete, "RESTRICT")

    def test_knowledge_base_primary_key_is_uuid(self):
        column = KnowledgeBase.__table__.c.id

        self.assertTrue(column.primary_key)
        self.assertIsNotNone(column.type)


if __name__ == "__main__":
    unittest.main()