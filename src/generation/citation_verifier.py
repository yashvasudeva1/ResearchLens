"""Citation verification module.

For each factual claim in an LLM-generated answer, verifies
whether the cited source evidence actually supports the claim.

This prevents the failure mode where a citation marker exists
but the source doesn't actually support the claim.
"""
import logging
from typing import Any

logger = logging.getLogger(__name__)


class CitationVerifier:
    
    def __init__(self, llm=None):
        self.llm = llm
    
    def verify(
        self,
        claims: list[dict],
        contexts: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Verify all claims against their cited evidence.
        
        Args:
            claims: list of {'text': ..., 'citations': [1, 2]}
            contexts: list of context dicts (1-indexed in citations)
        
        Returns:
            {
                'verified_claims': [
                    {'text': ..., 'citations': [1], 'supported': True, 'confidence': 0.95},
                    ...
                ],
                'claim_grounding_rate': 0.85,
                'citation_accuracy': 0.90,
                'unsupported_claim_rate': 0.15,
                'citation_completeness': 0.80,
            }
        """
        if not claims:
            return {
                'verified_claims': [],
                'claim_grounding_rate': 1.0,
                'citation_accuracy': 1.0,
                'unsupported_claim_rate': 0.0,
                'citation_completeness': 1.0,
            }
        
        verified_claims = []
        
        for claim in claims:
            result = self._verify_single_claim(claim, contexts)
            verified_claims.append(result)
        
        # Calculate metrics
        total = len(verified_claims)
        supported = sum(1 for c in verified_claims if c['supported'])
        with_citations = sum(1 for c in verified_claims if c['citations'])
        
        claim_grounding_rate = supported / total if total > 0 else 1.0
        unsupported_claim_rate = 1.0 - claim_grounding_rate
        citation_accuracy = (
            supported / with_citations if with_citations > 0 else 1.0
        )
        citation_completeness = with_citations / total if total > 0 else 0.0
        
        return {
            'verified_claims': verified_claims,
            'claim_grounding_rate': round(claim_grounding_rate, 4),
            'citation_accuracy': round(citation_accuracy, 4),
            'unsupported_claim_rate': round(unsupported_claim_rate, 4),
            'citation_completeness': round(citation_completeness, 4),
        }
    
    def _verify_single_claim(
        self,
        claim: dict,
        contexts: list[dict[str, Any]],
    ) -> dict:
        claim_text = claim['text']
        citation_indices = claim.get('citations', [])
        
        if not citation_indices:
            # Claim has no citations — unsupported by default
            return {
                'text': claim_text,
                'citations': [],
                'supported': False,
                'confidence': 0.0,
            }
        
        # Gather evidence texts for cited sources
        evidence_texts = []
        for idx in citation_indices:
            # Citations are 1-indexed
            if 1 <= idx <= len(contexts):
                evidence_texts.append(contexts[idx - 1].get('text', ''))
        
        if not evidence_texts:
            return {
                'text': claim_text,
                'citations': citation_indices,
                'supported': False,
                'confidence': 0.0,
            }
        
        # Verify using LLM or heuristic
        if self.llm:
            supported, confidence = self._verify_with_llm(claim_text, evidence_texts)
        else:
            supported, confidence = self._verify_with_heuristic(claim_text, evidence_texts)
        
        return {
            'text': claim_text,
            'citations': citation_indices,
            'supported': supported,
            'confidence': round(confidence, 4),
        }
    
    def _verify_with_heuristic(self, claim: str, evidences: list[str]) -> tuple[bool, float]:
        """Simple keyword-overlap heuristic for fast verification."""
        claim_tokens = set(claim.lower().split())
        # Remove common stop words
        stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'be', 'been',
                      'being', 'have', 'has', 'had', 'do', 'does', 'did', 'will',
                      'would', 'could', 'should', 'may', 'might', 'shall', 'can',
                      'to', 'of', 'in', 'for', 'on', 'with', 'at', 'by', 'from',
                      'it', 'its', 'this', 'that', 'and', 'or', 'but', 'not'}
        claim_tokens -= stop_words
        
        if not claim_tokens:
            return True, 0.5
        
        best_overlap = 0.0
        for evidence in evidences:
            evidence_tokens = set(evidence.lower().split()) - stop_words
            if not evidence_tokens:
                continue
            overlap = len(claim_tokens & evidence_tokens) / len(claim_tokens)
            best_overlap = max(best_overlap, overlap)
        
        supported = best_overlap > 0.4
        confidence = min(best_overlap, 1.0)
        
        return supported, confidence
    
    def _verify_with_llm(self, claim: str, evidences: list[str]) -> tuple[bool, float]:
        """LLM-based verification for higher accuracy."""
        evidence_text = "\n---\n".join(evidences)
        prompt = (
            "Determine if the following CLAIM is supported by the EVIDENCE.\n\n"
            f"CLAIM: {claim}\n\n"
            f"EVIDENCE:\n{evidence_text}\n\n"
            "Respond with ONLY one of:\n"
            "SUPPORTED (confidence: 0.X)\n"
            "NOT_SUPPORTED (confidence: 0.X)\n"
            "PARTIALLY_SUPPORTED (confidence: 0.X)"
        )
        
        try:
            response = self.llm.invoke(prompt)
            text = response.content if hasattr(response, 'content') else str(response)
            text = text.strip().upper()
            
            import re
            conf_match = re.search(r'CONFIDENCE:\s*([\d.]+)', text)
            confidence = float(conf_match.group(1)) if conf_match else 0.5
            
            if 'NOT_SUPPORTED' in text:
                return False, confidence
            elif 'PARTIALLY' in text:
                return True, confidence * 0.7
            else:  # SUPPORTED
                return True, confidence
        except Exception as e:
            logger.warning("LLM verification failed, using heuristic: %s", e)
            return self._verify_with_heuristic(claim, evidences)
