"""RAG query service with modular pipeline stages.

Pipeline:
    Query → Dense retrieval → BM25 → Hybrid fusion →
    Cross-encoder reranking → Context filtering → Evidence gate →
    LLM generation → Claim extraction → Citation verification →
    Final response

All ML models are loaded once at application startup and reused.
"""
import time
import logging
from typing import Any

from src.core.config import get_settings
from src.core.models import get_embedding_model, get_reranker_model
from src.core.qdrant import get_qdrant_client
from src.core.logging import request_id_var

from src.retrieval.user_search import UserDocumentSearcher
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import DocumentReranker
from src.retrieval.context_filter import ContextFilter

from src.generation.grounded_answer import GroundedAnswerGenerator
from src.generation.claim_extractor import ClaimExtractor
from src.generation.citation_verifier import CitationVerifier

logger = logging.getLogger(__name__)
settings = get_settings()


class RAGService:
    """Modular RAG pipeline service.
    
    Uses application-scoped models (not per-request instantiation).
    Each query goes through explicit, independently testable stages.
    """
    
    def __init__(self, llm):
        # Reuse application-scoped resources
        client = get_qdrant_client()
        embedding_model = get_embedding_model()
        
        dense_searcher = UserDocumentSearcher(
            qdrant_client=client,
            embedding_model=embedding_model,
            collection_name=settings.qdrant_collection,
        )
        
        self.hybrid = HybridSearcher(dense_searcher)
        self.reranker = DocumentReranker(settings.reranker_model)
        self.context_filter = ContextFilter(
            min_score=settings.context_filter_min_score,
            margin=settings.context_filter_margin,
            min_contexts=settings.min_contexts,
            max_contexts=settings.max_contexts,
        )
        self.generator = GroundedAnswerGenerator(
            llm=llm,
            min_evidence_score=settings.evidence_threshold,
        )
        self.claim_extractor = ClaimExtractor(llm=llm if settings.enable_claim_verification else None)
        self.citation_verifier = CitationVerifier(llm=llm if settings.enable_claim_verification else None)
        self.llm = llm
    
    def query(
        self,
        question: str,
        user_id: str,
        document_id: str | None = None,
        verify_citations: bool = True,
    ) -> dict[str, Any]:
        request_id = request_id_var.get('')
        total_start = time.time()
        
        # Stage 1: Hybrid retrieval (dense + BM25)
        retrieval_start = time.time()
        candidates = self.hybrid.search(
            query=question,
            user_id=user_id,
            document_id=document_id,
            dense_k=settings.dense_top_k,
            final_k=settings.hybrid_top_k,
        )
        retrieval_ms = (time.time() - retrieval_start) * 1000
        
        # Stage 2: Cross-encoder reranking
        reranking_start = time.time()
        reranked = self.reranker.rerank(
            query=question,
            documents=candidates,
            top_k=settings.rerank_top_k,
        )
        reranking_ms = (time.time() - reranking_start) * 1000
        
        # Stage 3: Context filtering
        filter_result = self.context_filter.filter(reranked)
        filtered_contexts = filter_result['contexts']
        evidence_decision = filter_result['decision']
        
        # Stage 4: LLM generation with evidence gate
        generation_start = time.time()
        gen_result = self.generator.answer(
            question=question,
            contexts=filtered_contexts,
            evidence_decision=evidence_decision,
        )
        generation_ms = (time.time() - generation_start) * 1000
        
        # Stage 5: Claim extraction + citation verification (optional)
        verification_ms = 0
        claims = None
        grounding_info = None
        
        if verify_citations and settings.enable_claim_verification and gen_result.get('grounded'):
            verify_start = time.time()
            extracted = self.claim_extractor.extract(gen_result['answer'], filtered_contexts)
            verification_result = self.citation_verifier.verify(extracted, filtered_contexts)
            verification_ms = (time.time() - verify_start) * 1000
            
            claims = verification_result['verified_claims']
            grounding_info = {
                'claim_count': len(claims),
                'supported_claims': sum(1 for c in claims if c['supported']),
                'claim_grounding_rate': verification_result['claim_grounding_rate'],
                'evidence_gate': evidence_decision,
            }
        else:
            grounding_info = {
                'claim_count': 0,
                'supported_claims': 0,
                'claim_grounding_rate': 1.0 if gen_result.get('grounded') else 0.0,
                'evidence_gate': evidence_decision,
            }
        
        total_ms = (time.time() - total_start) * 1000
        
        # Log structured query metrics (never log question content or API keys)
        logger.info(
            "query_complete request_id=%s user_id=%s document_id=%s "
            "retrieval_ms=%.1f reranking_ms=%.1f generation_ms=%.1f "
            "verification_ms=%.1f total_ms=%.1f "
            "candidates=%d reranked=%d final_contexts=%d "
            "evidence_gate=%s grounded=%s",
            request_id, user_id, document_id or 'all',
            retrieval_ms, reranking_ms, generation_ms,
            verification_ms, total_ms,
            len(candidates), len(reranked), len(filtered_contexts),
            evidence_decision, gen_result.get('grounded'),
        )
        
        return {
            'request_id': request_id,
            'answer': gen_result['answer'],
            'grounded': gen_result.get('grounded', False),
            'confidence': gen_result.get('confidence', 0.0),
            'citations': gen_result.get('citations', []),
            'claims': claims,
            'retrieval': {
                'dense_candidates': len(candidates),
                'hybrid_candidates': len(candidates),
                'reranked_candidates': len(reranked),
                'final_contexts': len(filtered_contexts),
            },
            'grounding': grounding_info,
            'latency': {
                'retrieval_ms': round(retrieval_ms, 1),
                'reranking_ms': round(reranking_ms, 1),
                'generation_ms': round(generation_ms, 1),
                'verification_ms': round(verification_ms, 1),
                'total_ms': round(total_ms, 1),
            },
            # Debug info (only used internally, not in prod response)
            '_debug': {
                'filter_result': filter_result,
                'reranked_contexts': [
                    {'page': c.get('page'), 'score': c.get('reranker_score'), 'text': c.get('text', '')[:200]}
                    for c in reranked
                ],
            } if settings.debug_mode else None,
        }