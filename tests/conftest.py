import pytest
from fastapi.testclient import TestClient

from src.main import app

class FakeLLMResponse:
    def __init__(self, content: str):
        self.content = content

class FakeLLM:
    def __init__(self, response: str = 'BERT is a transformer model. [Source 1]'):
        self.default_response = response
    
    def invoke(self, prompt: str) -> FakeLLMResponse:
        return FakeLLMResponse(self.default_response)

@pytest.fixture
def client():
    return TestClient(app)

@pytest.fixture
def fake_llm():
    return FakeLLM()

@pytest.fixture
def test_user_id():
    return 'test_user_regression'

@pytest.fixture
def other_user_id():
    return 'other_user_regression'
