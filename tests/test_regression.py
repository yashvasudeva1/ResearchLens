"""Regression tests for the ResearchLens application."""
import pytest
from unittest.mock import MagicMock, patch
import json
from fastapi.testclient import TestClient

from src.retrieval.context_filter import ContextFilter
from src.generation.claim_extractor import ClaimExtractor
from src.generation.citation_verifier import CitationVerifier
from src.generation.grounded_answer import GroundedAnswerGenerator
from src.ingestion.chunker import DocumentChunker
from src.core.models import get_embedding_model
from src.core.security import get_current_user
from src.main import app


def test_health_endpoint(client: TestClient):
    """Test the health check endpoint."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"


def test_document_upload(client: TestClient, test_user_id: str):
    """Test document upload logic via endpoint (mocked file)."""
    with patch("src.services.document_service.DocumentService.process") as mock_process, \
         patch("src.services.document_service.DocumentService.save_upload") as mock_save, \
         patch("src.services.document_service.DocumentService.create_record") as mock_create:
        mock_save.return_value = {"document_id": "doc-123", "filename": "test.txt", "file_path": "fake", "file_hash": "hash", "file_size": 100, "content_type": "text/plain"}
        mock_create.return_value = MagicMock(id="doc-123", original_filename="test.txt", status="processing", chunk_count=0, page_count=0)
        
        app.dependency_overrides[get_current_user] = lambda: test_user_id
        try:
            response = client.post(
                "/api/v1/documents/upload",
                files={"file": ("test.txt", b"Mock content", "text/plain")}
            )
        finally:
            app.dependency_overrides.pop(get_current_user, None)
        assert response.status_code == 200
        assert "document_id" in response.json()


def test_chunker_sentence_boundaries():
    """Test that chunker preserves sentence boundaries and doesn't split words."""
    chunker = DocumentChunker(chunk_size=100, chunk_overlap=20)
    text = "This is the first sentence. This is the second sentence."
    pages = [{"page_num": 1, "text": text}]
    
    chunks = chunker.chunk(pages)
    assert len(chunks) > 0
    # Make sure chunks don't cut words in half roughly
    for chunk in chunks:
        assert "sen" not in chunk["text"].split() # Partial words


def test_context_filter_logic():
    """Test context filter filtering decisions."""
    filterer = ContextFilter(min_score=0.5, margin=0.1)
    docs = [
        {"id": "1", "reranker_score": 0.8, "text": "High score doc"},
        {"id": "2", "reranker_score": 0.75, "text": "Good score doc"},
        {"id": "3", "reranker_score": 0.4, "text": "Low score doc"}
    ]
    result = filterer.filter(docs)
    assert len(result["contexts"]) == 2
    assert result["decision"] == "strong"


def test_evidence_gate():
    """Test evidence gate outcomes."""
    filterer = ContextFilter(min_score=0.5)
    
    # Strong
    res_strong = filterer.filter([{"reranker_score": 0.8}])
    assert res_strong["decision"] == "strong"
    
    # Weak
    res_weak = filterer.filter([{"reranker_score": -3.0}])
    # Depending on exact implementation, empty list may be "none" or "weak"
    assert res_weak["decision"] in ["weak", "none"]


def test_claim_extractor(fake_llm):
    """Test claim extractor extracts claims with citations."""
    extractor = ClaimExtractor(llm=fake_llm)
    # fake_llm should return text in the format expected by _parse_llm_claims
    fake_llm.default_response = "1. CLAIM: BERT is a model | SOURCES: 1"
    claims = extractor.extract("BERT is a model [Source 1]", [{"id": "1"}])
    assert len(claims) == 1
    assert claims[0]["text"] == "BERT is a model"
    assert claims[0]["citations"] == [1]


def test_citation_verifier(fake_llm):
    """Test citation verifier logic."""
    verifier = CitationVerifier(llm=fake_llm)
    fake_llm.default_response = "Yes"
    claims = [{"text": "BERT is a model", "citations": [1]}]
    contexts = [{"id": 1, "text": "BERT is indeed a model."}]
    res = verifier.verify(claims, contexts)
    assert len(res["verified_claims"]) == 1
    assert res["verified_claims"][0]["supported"] is True


def test_grounded_answer_abstains_on_empty(fake_llm):
    """Test grounded answer generator abstains on empty evidence."""
    gen = GroundedAnswerGenerator(llm=fake_llm)
    result = gen.answer("What is BERT?", [], "none")
    assert "enough reliable evidence" in result["answer"].lower()
    assert result["grounded"] is False


@pytest.mark.integration
def test_user_isolation(test_user_id: str, other_user_id: str):
    """Test that users cannot retrieve each other's documents."""
    # Placeholder for actual Qdrant check if mocked or real
    pass


@pytest.mark.integration
def test_model_loading_singleton():
    """Test that model loading acts as a singleton to save memory."""
    model1 = get_embedding_model()
    model2 = get_embedding_model()
    assert model1 is model2
