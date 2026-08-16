"""Post-reranking context quality filter.

Filters reranked results to only keep contexts with sufficient
relevance scores, preventing weak/irrelevant evidence from
reaching the LLM.

Design rationale for default thresholds:
- The cross-encoder/ms-marco-MiniLM-L-6-v2 outputs raw logits, not probabilities.
- Empirically, scores > -2.0 indicate strong relevance.
- Scores between -2.0 and -5.0 indicate moderate relevance.
- Scores < -5.0 are typically irrelevant.
- The margin threshold (6.0) catches cases where the best result is good
  but subsequent results drop sharply in quality.
- These thresholds should be calibrated using the evaluation dataset.
"""
from typing import Any
import logging

logger = logging.getLogger(__name__)


class ContextFilter:
    
    def __init__(
        self,
        min_score: float = -5.0,
        margin: float = 6.0,
        min_contexts: int = 1,
        max_contexts: int = 5,
        dedup_threshold: float = 0.7,
    ):
        self.min_score = min_score
        self.margin = margin
        self.min_contexts = min_contexts
        self.max_contexts = max_contexts
        self.dedup_threshold = dedup_threshold
    
    def filter(self, contexts: list[dict[str, Any]]) -> dict[str, Any]:
        """Filter contexts by relevance quality.
        
        Returns dict with:
        - 'contexts': filtered list
        - 'removed': list of removed contexts with reason
        - 'best_score': best reranker score
        - 'decision': 'strong' | 'weak' | 'none'
        """
        if not contexts:
            return {'contexts': [], 'removed': [], 'best_score': None, 'decision': 'none'}
        
        sorted_ctx = sorted(contexts, key=lambda x: x.get('reranker_score', float('-inf')), reverse=True)
        best_score = sorted_ctx[0].get('reranker_score', float('-inf'))
        
        kept = []
        removed = []
        seen_texts = []
        
        for ctx in sorted_ctx:
            score = ctx.get('reranker_score', float('-inf'))
            reason = None
            
            # Check absolute threshold
            if score < self.min_score:
                reason = f'below_min_score ({score:.2f} < {self.min_score})'
            # Check margin from best
            elif (best_score - score) > self.margin:
                reason = f'beyond_margin ({best_score:.2f} - {score:.2f} = {best_score - score:.2f} > {self.margin})'
            # Check near-duplicate
            elif self._is_near_duplicate(ctx.get('text', ''), seen_texts):
                reason = 'near_duplicate'
            # Check max contexts
            elif len(kept) >= self.max_contexts:
                reason = 'max_contexts_reached'
            
            if reason and len(kept) >= self.min_contexts:
                removed.append({**ctx, 'filter_reason': reason})
            elif reason and len(kept) < self.min_contexts:
                # Force keep even if below threshold to meet minimum
                kept.append(ctx)
                seen_texts.append(set(ctx.get('text', '').lower().split()))
            else:
                kept.append(ctx)
                seen_texts.append(set(ctx.get('text', '').lower().split()))
        
        # Determine evidence quality
        if not kept:
            decision = 'none'
        elif best_score > -2.0:
            decision = 'strong'
        elif best_score > self.min_score:
            decision = 'weak'
        else:
            decision = 'none'
        
        logger.info(
            "Context filter: %d/%d kept, best_score=%.2f, decision=%s",
            len(kept), len(contexts), best_score, decision
        )
        
        return {
            'contexts': kept,
            'removed': removed,
            'best_score': best_score,
            'decision': decision,
        }
    
    def _is_near_duplicate(self, text: str, seen: list[set]) -> bool:
        if not seen or not text:
            return False
        tokens = set(text.lower().split())
        if not tokens:
            return False
        for seen_tokens in seen:
            if not seen_tokens:
                continue
            intersection = len(tokens & seen_tokens)
            union = len(tokens | seen_tokens)
            if union > 0 and (intersection / union) > self.dedup_threshold:
                return True
        return False
