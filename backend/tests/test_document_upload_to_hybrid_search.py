
import os
import tempfile
import unittest
import uuid
import traceback
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, text
from sqlalchemy.engine import make_url
from sqlalchemy.orm import sessionmaker

from app.db.session import get_db
from app.main import app


TEST_DATABASE_URL = os.getenv("RAG_ASTRA_TEST_DATABASE_URL")


@unittest.skipUnless(
    TEST_DATABASE_URL,
    "Set RAG_ASTRA_TEST_DATABASE_URL to run PostgreSQL integration tests.",
)
class TestDocumentUploadToHybridSearch(unittest.TestCase):
    """Exercise upload, real processing, persistence, and hybrid search."""

    @classmethod
    def setUpClass(cls):
        url = make_url(os.environ["RAG_ASTRA_TEST_DATABASE_URL"])

        if url.drivername in {"postgresql", "postgres"}:
            url = url.set(drivername="postgresql+psycopg")

        cls.schema_name = f"rag_astra_e2e_{uuid.uuid4().hex}"
        cls.admin_engine = create_engine(
            url,
            pool_pre_ping=True,
            connect_args={"connect_timeout": 10},
        )
        cls.engine = None
        cls.schema_created = False

        try:
            with cls.admin_engine.begin() as connection:
                connection.execute(
                    text(f'CREATE SCHEMA "{cls.schema_name}"')
                )
            cls.schema_created = True

            cls.engine = create_engine(
                url,
                connect_args={
                    "options": f"-csearch_path={cls.schema_name},extensions,public",
                    "connect_timeout": 10,
                },
                pool_pre_ping=True,
            )

            migration_config = Config("alembic.ini")
            migration_connection = cls.engine.connect()
            migration_config.attributes["connection"] = (
                migration_connection
            )

            try:
                command.upgrade(migration_config, "head")
            finally:
                migration_connection.close()

            cls.SessionFactory = sessionmaker(
                bind=cls.engine,
                autoflush=False,
                expire_on_commit=False,
            )

        except Exception:
            if cls.engine is not None:
                cls.engine.dispose()

            try:
                if cls.schema_created:
                    with cls.admin_engine.begin() as connection:
                        connection.execute(
                            text(
                                f'DROP SCHEMA IF EXISTS '
                                f'"{cls.schema_name}" CASCADE'
                            )
                        )
                    cls.schema_created = False
            finally:
                cls.admin_engine.dispose()
            raise

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "engine", None) is not None:
            cls.engine.dispose()

        if getattr(cls, "admin_engine", None) is not None:
            try:
                if getattr(cls, "schema_created", False):
                    with cls.admin_engine.begin() as connection:
                        connection.execute(
                            text(
                                f'DROP SCHEMA IF EXISTS '
                                f'"{cls.schema_name}" CASCADE'
                            )
                        )
                    cls.schema_created = False
            finally:
                cls.admin_engine.dispose()

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.settings = SimpleNamespace(
            storage_dir=Path(self.temp_dir.name),
            max_upload_size_bytes=1024 * 1024,
            allowed_document_extensions=(
                ".pdf",
                ".docx",
                ".txt",
                ".md",
            ),
        )

        self.storage_settings_patcher = patch(
            "app.services.document_storage.get_settings",
            return_value=self.settings,
        )
        self.parser_settings_patcher = patch(
            "app.services.document_parser.get_settings",
            return_value=self.settings,
        )

        self.storage_settings_patcher.start()
        self.parser_settings_patcher.start()

        self.previous_db_override = app.dependency_overrides.get(get_db)

        def override_get_db():
            with self.SessionFactory() as session:
                yield session

        app.dependency_overrides[get_db] = override_get_db
        self.client = TestClient(app, raise_server_exceptions=True)

    def tearDown(self):
        self.client.close()

        if self.previous_db_override is None:
            app.dependency_overrides.pop(get_db, None)
        else:
            app.dependency_overrides[get_db] = self.previous_db_override

        self.parser_settings_patcher.stop()
        self.storage_settings_patcher.stop()
        self.temp_dir.cleanup()

    def test_upload_process_and_hybrid_search_real_document(self):
        run_token = uuid.uuid4().hex[:12].upper()
        distinctive_passage = (
            f"The cobalt lighthouse project ORBIT-{run_token} stores "
            "decision evidence for enterprise knowledge retrieval. "
            "Its documented purpose is to help analysts find the "
            "correct source passage and verify supporting evidence."
        )
        filename = "rag-astra-e2e.txt"

        # 1. Upload through the real HTTP API.
        upload_response = self.client.post(
            "/api/v1/documents",
            files={
                "file": (
                    filename,
                    distinctive_passage.encode("utf-8"),
                    "text/plain",
                )
            },
        )

        self.assertEqual(
            upload_response.status_code,
            201,
            upload_response.text,
        )

        uploaded_document = upload_response.json()
        document_id = uploaded_document["id"]

        self.assertEqual(uploaded_document["status"], "pending")
        self.assertTrue(
            (Path(self.temp_dir.name) / filename).is_file()
            or any(Path(self.temp_dir.name).iterdir()),
            "The uploaded file should exist in temporary storage.",
        )

        # 2. Run the real parser, chunker, embedding model,
        #    and PostgreSQL persistence pipeline.
        process_response = self.client.post(
            f"/api/v1/documents/{document_id}/process"
        )

        self.assertEqual(
            process_response.status_code,
            200,
            process_response.text,
        )
        self.assertEqual(process_response.json()["status"], "ready")

        # 3. Verify persisted chunks and embeddings in PostgreSQL.
        from app.models import Document, DocumentChunk
        from app.models.document_chunk_embedding import (
            DocumentChunkEmbedding,
        )

        with self.SessionFactory() as session:
            document = session.get(Document, uuid.UUID(document_id))
            self.assertIsNotNone(document)
            self.assertEqual(document.status, "ready")
            self.assertEqual(document.filename, filename)

            chunks = (
                session.query(DocumentChunk)
                .filter(DocumentChunk.document_id == document.id)
                .all()
            )
            self.assertGreater(len(chunks), 0)

            chunk_ids = [chunk.id for chunk in chunks]
            embeddings = (
                session.query(DocumentChunkEmbedding)
                .filter(
                    DocumentChunkEmbedding.chunk_id.in_(chunk_ids)
                )
                .all()
            )
            self.assertEqual(len(embeddings), len(chunks))
            self.assertTrue(
                all(
                    len(embedding.embedding) == 384
                    for embedding in embeddings
                )
            )

        # 4. Search through the real API. Diagnose response-model
        #    construction if it is the source of the HTTP 500.
        from app.schemas.search import HybridSearchResponse

        original_response_class = HybridSearchResponse

        def diagnostic_response(**kwargs):
            try:
                return original_response_class(**kwargs)
            except Exception:
                print("\nRESPONSE_CONSTRUCTION_EXCEPTION:")
                traceback.print_exc()
                raise

        with patch(
            "app.api.search.HybridSearchResponse",
            side_effect=diagnostic_response,
        ):
            search_response = self.client.post(
                "/api/v1/search",
                json={
                    "query": f"cobalt lighthouse ORBIT-{run_token}",
                    "limit": 5,
                },
            )

        self.assertEqual(
            search_response.status_code,
            200,
            search_response.text,
        )

        search_data = search_response.json()
        self.assertGreater(search_data["returned"], 0)

        matching_results = [
            item
            for item in search_data["items"]
            if f"ORBIT-{run_token}" in item["text"]
        ]
        self.assertTrue(
            matching_results,
            "Hybrid search did not return the distinctive source passage.",
        )

        best_match = matching_results[0]
        self.assertEqual(best_match["filename"], filename)
        self.assertEqual(best_match["document_id"], document_id)
        self.assertIsNotNone(best_match["rrf_score"])

        print(
            "\nEND_TO_END_RESULT=passed"
            "\nUPLOAD=passed"
            "\nPROCESSING=passed"
            "\nPOSTGRES_CHUNKS_AND_EMBEDDINGS=passed"
            "\nHYBRID_SEARCH=passed"
            f"\nMATCHED_SOURCE={best_match['filename']}"
        )


if __name__ == "__main__":
    unittest.main()
