import os

import pytest


def pytest_configure(config):
    """
    PostgreSQL integration tests must use an explicitly configured
    RAG_ASTRA_TEST_DATABASE_URL.

    Never fall back to the application's DATABASE_URL.
    """

    if not os.getenv("RAG_ASTRA_TEST_DATABASE_URL"):
        return


def pytest_report_header(config):
    if os.getenv("RAG_ASTRA_TEST_DATABASE_URL"):
        return "PostgreSQL integration tests: explicitly configured test database"

    return "PostgreSQL integration tests: skipped (no test database configured)"
