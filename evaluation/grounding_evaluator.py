"""Grounding and citation quality evaluator.

Computes:
- Citation Accuracy: Do cited sources support the claims?
- Citation Completeness: Do all claims have citations?
- Unsupported Claim Rate: What % of claims are unsupported?
- Abstention Accuracy: Correct refusal of unanswerable questions?
- False Answer Rate: Answering unanswerable questions confidently?
- Over-Abstention Rate: Refusing answerable questions?
"""
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class GroundingEvaluator:
    """Evaluates grounding and citation accuracy."""
    
    def evaluate_single(
        self,
        claims: Optional[list[dict[str, Any]]],
        answerable: bool,
        abstained: bool,
        grounded: bool,
    ) -> dict[str, Any]:
        """Evaluate grounding quality for a single query."""
        metrics = {}
        
        # Abstention evaluation
        if answerable:
            metrics['false_abstention'] = abstained  # Should have answered but didn't
        else:
            metrics['correct_abstention'] = abstained  # Correctly refused
            metrics['false_answer'] = not abstained  # Should have refused but answered
        
        # Claim-level metrics (only if claims are available)
        if claims:
            total = len(claims)
            supported = sum(1 for c in claims if c.get('supported', False))
            with_citations = sum(1 for c in claims if c.get('citations'))
            
            metrics['claim_count'] = total
            metrics['supported_claims'] = supported
            metrics['claim_grounding_rate'] = supported / total if total > 0 else 1.0
            metrics['unsupported_claim_rate'] = 1.0 - (supported / total if total > 0 else 1.0)
            metrics['citation_completeness'] = with_citations / total if total > 0 else 0.0
            metrics['citation_accuracy'] = supported / with_citations if with_citations > 0 else 1.0
        
        return metrics
    
    def evaluate_batch(self, results: list[dict[str, Any]]) -> dict[str, float]:
        """Aggregate grounding metrics."""
        if not results:
            return {}
        
        aggregated = {}
        
        # Numeric averages
        numeric_keys = ['claim_grounding_rate', 'unsupported_claim_rate', 'citation_completeness', 'citation_accuracy']
        for key in numeric_keys:
            values = [r[key] for r in results if key in r]
            if values:
                aggregated[key] = round(sum(values) / len(values), 4)
        
        # Abstention metrics
        correct_abstentions = [r.get('correct_abstention', False) for r in results if 'correct_abstention' in r]
        false_answers = [r.get('false_answer', False) for r in results if 'false_answer' in r]
        false_abstentions = [r.get('false_abstention', False) for r in results if 'false_abstention' in r]
        
        if correct_abstentions:
            aggregated['abstention_accuracy'] = round(sum(correct_abstentions) / len(correct_abstentions), 4)
        if false_answers:
            aggregated['false_answer_rate'] = round(sum(false_answers) / len(false_answers), 4)
        if false_abstentions:
            aggregated['over_abstention_rate'] = round(sum(false_abstentions) / len(false_abstentions), 4)
        
        return aggregated
