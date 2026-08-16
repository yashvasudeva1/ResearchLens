"""Retrieval quality evaluator.

Computes standard IR metrics for the user-document RAG pipeline:
- Recall@K (1, 3, 5, 10)
- Precision@K
- MRR (Mean Reciprocal Rank)
- NDCG@K
- Hit Rate
- Context Precision
- Context Recall
"""
import math
import logging
from typing import Any

logger = logging.getLogger(__name__)


class RetrievalEvaluator:
    """Evaluates retrieval quality against ground truth."""
    
    def evaluate_single(
        self,
        retrieved_pages: list[int],
        expected_pages: list[int],
    ) -> dict[str, float]:
        """Evaluate a single query's retrieval results."""
        if not expected_pages:
            return {
                'recall_at_1': 0.0, 'recall_at_3': 0.0,
                'recall_at_5': 0.0, 'recall_at_10': 0.0,
                'precision_at_1': 0.0, 'precision_at_3': 0.0,
                'precision_at_5': 0.0,
                'mrr': 0.0, 'hit': 0.0,
                'ndcg_at_5': 0.0, 'ndcg_at_10': 0.0,
            }
        
        expected_set = set(expected_pages)
        
        def recall_at_k(k: int) -> float:
            retrieved_set = set(retrieved_pages[:k])
            return len(retrieved_set & expected_set) / len(expected_set)
        
        def precision_at_k(k: int) -> float:
            retrieved_set = set(retrieved_pages[:k])
            return len(retrieved_set & expected_set) / k if k > 0 else 0.0
        
        def mrr() -> float:
            for i, page in enumerate(retrieved_pages):
                if page in expected_set:
                    return 1.0 / (i + 1)
            return 0.0
        
        def ndcg_at_k(k: int) -> float:
            dcg = 0.0
            for i, page in enumerate(retrieved_pages[:k]):
                if page in expected_set:
                    dcg += 1.0 / math.log2(i + 2)
            idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(expected_set), k)))
            return dcg / idcg if idcg > 0 else 0.0
        
        hit = 1.0 if any(p in expected_set for p in retrieved_pages) else 0.0
        
        return {
            'recall_at_1': recall_at_k(1),
            'recall_at_3': recall_at_k(3),
            'recall_at_5': recall_at_k(5),
            'recall_at_10': recall_at_k(10),
            'precision_at_1': precision_at_k(1),
            'precision_at_3': precision_at_k(3),
            'precision_at_5': precision_at_k(5),
            'mrr': mrr(),
            'hit': hit,
            'ndcg_at_5': ndcg_at_k(5),
            'ndcg_at_10': ndcg_at_k(10),
        }
    
    def evaluate_batch(
        self,
        results: list[dict[str, Any]],
    ) -> dict[str, float]:
        """Evaluate a batch of queries. Each result has 'retrieved_pages' and 'expected_pages'."""
        if not results:
            return {}
        
        all_metrics = [self.evaluate_single(r['retrieved_pages'], r['expected_pages']) for r in results]
        
        avg_metrics = {}
        for key in all_metrics[0]:
            avg_metrics[key] = sum(m[key] for m in all_metrics) / len(all_metrics)
        
        return {k: round(v, 4) for k, v in avg_metrics.items()}
