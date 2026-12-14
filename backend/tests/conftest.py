
import os

import pytest


def pytest_configure(config):
    """
    Configure PostgreSQL integration tests.

    Priority:
    1. Explicit RAG_ASTRA_TEST_DATABASE_URL
    2. Existing DATABASE_URL from the project's .env
    """

    if os.getenv("RAG_ASTRA_TEST_DATABASE_URL"):
        return

    from app.core.config import get_settings

    database_url = get_settings().database_url

    if database_url:
        os.environ["RAG_ASTRA_TEST_DATABASE_URL"] = database_url
