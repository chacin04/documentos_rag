import os

import pytest
from fastapi.testclient import TestClient

os.environ["CHROMA_PERSIST_DIR"] = "./data/test_chroma"
os.environ["APP_ENV"] = "test"
os.environ["LLM_PROVIDER_PRIORITY"] = "local"

from app.main import app


@pytest.fixture
def test_client():
    with TestClient(app) as client:
        yield client
