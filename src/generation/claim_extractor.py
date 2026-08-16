"""Claim-level extraction from generated answers.

Extracts individual factual claims and their associated
citation markers from an LLM-generated answer. This enables
claim-level grounding verification.
"""
import re
import logging
from typing import Any

logger = logging.getLogger(__name__)


class ClaimExtractor:
    
    def __init__(self, llm=None):
        """Initialize claim extractor.
        
        Args:
            llm: LLM instance for extraction. If None, uses
                 regex-based extraction (faster, less accurate).
        """
        self.llm = llm
    
    def extract(self, answer: str, contexts: list[dict[str, Any]]) -> list[dict]:
        """Extract factual claims from an answer.
        
        Returns list of:
        {
            'text': 'BERT is based on transformers.',
            'citations': [1],  # source indices referenced
        }
        """
        if self.llm:
            return self._extract_with_llm(answer, contexts)
        return self._extract_with_regex(answer)
    
    def _extract_with_regex(self, answer: str) -> list[dict]:
        """Fast regex-based claim extraction.
        
        Splits answer into sentences and maps citation markers.
        """
        # Split into sentences
        sentences = re.split(r'(?<=[.!?])\s+', answer.strip())
        claims = []
        
        for sentence in sentences:
            sentence = sentence.strip()
            if not sentence or len(sentence) < 10:
                continue
            
            # Skip abstention/hedging sentences
            if any(phrase in sentence.lower() for phrase in [
                "i couldn't find", "not enough evidence",
                "based on the provided", "according to the sources",
                "the document does not", "no information"
            ]):
                continue
            
            # Find citation markers [Source N]
            citations = [int(m) for m in re.findall(r'\[Source\s+(\d+)\]', sentence)]
            
            # Clean citation markers from text
            clean_text = re.sub(r'\s*\[Source\s+\d+\]', '', sentence).strip()
            
            if clean_text:
                claims.append({
                    'text': clean_text,
                    'citations': citations,
                })
        
        return claims
    
    def _extract_with_llm(self, answer: str, contexts: list[dict]) -> list[dict]:
        """LLM-based claim extraction for higher accuracy."""
        prompt = (
            "Extract each individual factual claim from the following answer. "
            "For each claim, list which [Source N] citations it references. "
            "Return ONLY a numbered list in this exact format:\n"
            "1. CLAIM: <claim text> | SOURCES: <comma-separated source numbers or 'none'>\n\n"
            f"Answer:\n{answer}\n\nClaims:"
        )
        
        try:
            response = self.llm.invoke(prompt)
            text = response.content if hasattr(response, 'content') else str(response)
            return self._parse_llm_claims(text)
        except Exception as e:
            logger.warning("LLM claim extraction failed, falling back to regex: %s", e)
            return self._extract_with_regex(answer)
    
    def _parse_llm_claims(self, text: str) -> list[dict]:
        claims = []
        for line in text.strip().split('\n'):
            line = line.strip()
            match = re.match(r'\d+\.\s*CLAIM:\s*(.+?)\s*\|\s*SOURCES:\s*(.+)', line, re.IGNORECASE)
            if match:
                claim_text = match.group(1).strip()
                sources_str = match.group(2).strip()
                if sources_str.lower() == 'none':
                    citations = []
                else:
                    citations = [int(s.strip()) for s in re.findall(r'\d+', sources_str)]
                claims.append({'text': claim_text, 'citations': citations})
        return claims
