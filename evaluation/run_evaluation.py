"""ResearchLens evaluation runner.

Runs the complete evaluation suite against a test document
and produces a formatted summary report.

Usage:
    python -m evaluation.run_evaluation

Requires:
    - A test document uploaded with a known document_id and user_id
    - The API server running (or direct module access)
"""
import json
import time
import sys
import os
import logging
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from dotenv import load_dotenv
load_dotenv()

from src.core.config import get_settings
from src.core.models import get_embedding_model, get_reranker_model
from src.core.qdrant import get_qdrant_client
from src.retrieval.user_search import UserDocumentSearcher
from src.retrieval.hybrid_search import HybridSearcher
from src.retrieval.reranker import DocumentReranker
from src.retrieval.context_filter import ContextFilter
from src.generation.llm import create_llm
from src.generation.grounded_answer import GroundedAnswerGenerator
from src.generation.claim_extractor import ClaimExtractor
from src.generation.citation_verifier import CitationVerifier

from evaluation.retrieval_evaluator import RetrievalEvaluator
from evaluation.generation_evaluator import GenerationEvaluator
from evaluation.grounding_evaluator import GroundingEvaluator

logger = logging.getLogger(__name__)


def load_dataset(path: str = None) -> list[dict]:
    if path is None:
        path = str(Path(__file__).parent / 'dataset.json')
    with open(path, 'r', encoding='utf-8') as f:
        return json.load(f)


def run_retrieval_evaluation(
    dataset: list[dict],
    user_id: str,
    document_id: str,
) -> dict:
    """Run retrieval-only evaluation."""
    print('\n' + '=' * 60)
    print('RETRIEVAL EVALUATION')
    print('=' * 60)
    
    settings = get_settings()
    embedding_model = get_embedding_model()
    client = get_qdrant_client()
    
    searcher = UserDocumentSearcher(
        qdrant_client=client,
        embedding_model=embedding_model,
        collection_name=settings.qdrant_collection,
    )
    hybrid = HybridSearcher(searcher)
    reranker = DocumentReranker(settings.reranker_model)
    
    evaluator = RetrievalEvaluator()
    results = []
    
    answerable_items = [item for item in dataset if item.get('answerable', True) and item.get('expected_pages')]
    
    for item in answerable_items:
        question = item['question']
        expected_pages = item.get('expected_pages', [])
        
        # Run retrieval pipeline
        candidates = hybrid.search(
            query=question,
            user_id=user_id,
            document_id=document_id,
            dense_k=30,
            final_k=10,
        )
        
        reranked = reranker.rerank(
            query=question,
            documents=candidates,
            top_k=10,
        )
        
        retrieved_pages = [r.get('page') for r in reranked if r.get('page') is not None]
        
        print(f'\nQ: {question}')
        print(f'  Expected pages: {expected_pages}')
        print(f'  Retrieved pages: {retrieved_pages[:5]}')
        
        results.append({
            'retrieved_pages': retrieved_pages,
            'expected_pages': expected_pages,
        })
    
    metrics = evaluator.evaluate_batch(results)
    
    print('\n' + '-' * 40)
    print('Retrieval Metrics:')
    for key, value in sorted(metrics.items()):
        print(f'  {key}: {value:.4f}')
    
    return metrics


def run_generation_evaluation(
    dataset: list[dict],
    user_id: str,
    document_id: str,
) -> tuple[dict, dict, dict]:
    """Run full generation + grounding evaluation."""
    print('\n' + '=' * 60)
    print('GENERATION & GROUNDING EVALUATION')
    print('=' * 60)
    
    settings = get_settings()
    embedding_model = get_embedding_model()
    client = get_qdrant_client()
    
    searcher = UserDocumentSearcher(
        qdrant_client=client,
        embedding_model=embedding_model,
        collection_name=settings.qdrant_collection,
    )
    hybrid = HybridSearcher(searcher)
    reranker = DocumentReranker(settings.reranker_model)
    context_filter = ContextFilter(
        min_score=settings.context_filter_min_score,
        margin=settings.context_filter_margin,
    )
    
    llm = create_llm()
    generator = GroundedAnswerGenerator(llm=llm)
    claim_extractor = ClaimExtractor(llm=llm)
    citation_verifier = CitationVerifier(llm=llm)
    
    gen_evaluator = GenerationEvaluator()
    grounding_evaluator = GroundingEvaluator()
    
    gen_results = []
    grounding_results = []
    latencies = []
    
    for item in dataset:
        question = item['question']
        answerable = item.get('answerable', True)
        reference = item.get('reference_answer')
        category = item.get('category', 'factual')
        
        print(f'\nQ: {question} [{category}]')
        
        start = time.time()
        
        candidates = hybrid.search(
            query=question, user_id=user_id,
            document_id=document_id, dense_k=30, final_k=10,
        )
        reranked = reranker.rerank(query=question, documents=candidates, top_k=5)
        filter_result = context_filter.filter(reranked)
        filtered = filter_result['contexts']
        decision = filter_result['decision']
        
        gen_result = generator.answer(
            question=question, contexts=filtered,
            evidence_decision=decision,
        )
        
        elapsed_ms = (time.time() - start) * 1000
        latencies.append(elapsed_ms)
        
        answer = gen_result['answer']
        grounded = gen_result.get('grounded', False)
        
        # Claim verification
        claims = None
        if grounded:
            extracted = claim_extractor.extract(answer, filtered)
            verification = citation_verifier.verify(extracted, filtered)
            claims = verification['verified_claims']
        
        context_texts = [c.get('text', '') for c in filtered]
        
        abstained = gen_evaluator._is_abstention(answer)
        print(f'  Answer: {answer[:100]}...')
        print(f'  Grounded: {grounded}, Abstained: {abstained}, Decision: {decision}')
        
        gen_metrics = gen_evaluator.evaluate_single(
            question=question, answer=answer,
            contexts=context_texts, reference_answer=reference,
            answerable=answerable,
        )
        gen_results.append(gen_metrics)
        
        grounding_metrics = grounding_evaluator.evaluate_single(
            claims=claims, answerable=answerable,
            abstained=abstained, grounded=grounded,
        )
        grounding_results.append(grounding_metrics)
    
    gen_agg = gen_evaluator.evaluate_batch(gen_results)
    grounding_agg = grounding_evaluator.evaluate_batch(grounding_results)
    
    # Latency stats
    latencies.sort()
    latency_stats = {}
    if latencies:
        latency_stats['p50_ms'] = round(latencies[len(latencies)//2], 1)
        latency_stats['p95_ms'] = round(latencies[int(len(latencies)*0.95)], 1)
        latency_stats['mean_ms'] = round(sum(latencies)/len(latencies), 1)
    
    return gen_agg, grounding_agg, latency_stats


def print_report(retrieval_metrics: dict, gen_metrics: dict, grounding_metrics: dict, latency_stats: dict):
    print('\n' + '=' * 60)
    print('RESEARCHLENS EVALUATION REPORT')
    print('=' * 60)
    
    print('\nRetrieval')
    print('-' * 40)
    for key in ['recall_at_1', 'recall_at_3', 'recall_at_5', 'mrr', 'ndcg_at_5', 'hit']:
        if key in retrieval_metrics:
            print(f'  {key}: {retrieval_metrics[key]:.4f}')
    
    print('\nGeneration')
    print('-' * 40)
    for key in sorted(gen_metrics):
        print(f'  {key}: {gen_metrics[key]:.4f}')
    
    print('\nGrounding')
    print('-' * 40)
    for key in sorted(grounding_metrics):
        print(f'  {key}: {grounding_metrics[key]:.4f}')
    
    print('\nPerformance')
    print('-' * 40)
    for key, value in latency_stats.items():
        print(f'  {key}: {value}')


def main():
    user_id = os.environ.get('EVAL_USER_ID', 'test_user_001')
    document_id = os.environ.get('EVAL_DOCUMENT_ID', '')
    
    if not document_id:
        print('Set EVAL_DOCUMENT_ID environment variable to the test document ID.')
        print('Example: set EVAL_DOCUMENT_ID=abc-123 && python -m evaluation.run_evaluation')
        sys.exit(1)
    
    dataset = load_dataset()
    print(f'Loaded {len(dataset)} evaluation questions.')
    print(f'User ID: {user_id}')
    print(f'Document ID: {document_id}')
    
    retrieval_metrics = run_retrieval_evaluation(dataset, user_id, document_id)
    gen_metrics, grounding_metrics, latency_stats = run_generation_evaluation(dataset, user_id, document_id)
    
    print_report(retrieval_metrics, gen_metrics, grounding_metrics, latency_stats)


if __name__ == '__main__':
    main()
