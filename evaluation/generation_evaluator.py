"""Generation quality evaluator.

Computes:
- Faithfulness: Does the answer only contain information from the context?
- Answer Relevance: Does the answer address the question?
- Answer Correctness: Is the answer factually correct vs reference?
- Groundedness: Is the answer grounded in retrieved evidence?

Uses deterministic checks first, then optional LLM-as-judge.
"""
import re
import logging
from typing import Any, Optional

logger = logging.getLogger(__name__)


class GenerationEvaluator:
    """Evaluates the quality of generated answers."""
    
    def __init__(self, llm: Any = None):
        """Initialize with an optional LLM for as-judge metrics."""
        self.llm = llm
    
    def evaluate_single(
        self,
        question: str,
        answer: str,
        contexts: list[str],
        reference_answer: Optional[str] = None,
        answerable: bool = True,
    ) -> dict[str, Any]:
        """Evaluate a single generated answer."""
        metrics = {}
        
        # Deterministic: Did the system answer or abstain?
        abstained = self._is_abstention(answer)
        metrics['abstained'] = abstained
        
        # Deterministic: Answerable question answered?
        if answerable:
            metrics['answerable_answered'] = not abstained
        else:
            # Unanswerable question: abstention is correct
            metrics['unanswerable_refused'] = abstained
        
        # Deterministic: Citation presence
        citation_count = len(re.findall(r'\[Source\s+\d+\]', answer))
        metrics['citation_count'] = citation_count
        metrics['has_citations'] = citation_count > 0
        
        # Deterministic: Answer length
        metrics['answer_length'] = len(answer)
        
        # Heuristic: Groundedness (keyword overlap with contexts)
        if contexts and not abstained:
            context_text = ' '.join(contexts).lower()
            answer_words = set(answer.lower().split())
            stop_words = {'the', 'a', 'an', 'is', 'are', 'was', 'were', 'in', 'on', 'at', 'to', 'for', 'of', 'and', 'or', 'but', 'it', 'this', 'that', 'with', 'as', 'by', 'from'}
            content_words = answer_words - stop_words
            if content_words:
                grounded_words = sum(1 for w in content_words if w in context_text)
                metrics['groundedness'] = grounded_words / len(content_words)
            else:
                metrics['groundedness'] = 1.0
        else:
            metrics['groundedness'] = 1.0 if abstained else 0.0
        
        # LLM-as-judge (optional)
        if self.llm and not abstained:
            try:
                metrics['faithfulness'] = self._judge_faithfulness(answer, contexts)
                metrics['answer_relevance'] = self._judge_relevance(question, answer)
                if reference_answer:
                    metrics['answer_correctness'] = self._judge_correctness(answer, reference_answer)
            except Exception as e:
                logger.warning("LLM judge failed: %s", e)
        
        return metrics
    
    def evaluate_batch(self, results: list[dict[str, Any]]) -> dict[str, float]:
        """Aggregate metrics across a batch of evaluations."""
        if not results:
            return {}
        
        # Collect all numeric metrics
        numeric_keys = set()
        for r in results:
            for k, v in r.items():
                if isinstance(v, (int, float)) and not isinstance(v, bool):
                    numeric_keys.add(k)
        
        aggregated = {}
        for key in sorted(numeric_keys):
            values = [r[key] for r in results if key in r]
            if values:
                aggregated[key] = round(sum(values) / len(values), 4)
        
        # Boolean aggregations
        bool_keys = ['abstained', 'has_citations', 'answerable_answered', 'unanswerable_refused']
        for key in bool_keys:
            values = [r[key] for r in results if key in r]
            if values:
                aggregated[f'{key}_rate'] = round(sum(values) / len(values), 4)
        
        return aggregated
    
    def _is_abstention(self, answer: str) -> bool:
        """Check if the answer is a refusal/abstention."""
        abstention_phrases = [
            "couldn't find enough",
            "could not find enough",
            "not enough reliable evidence",
            "no relevant information",
            "cannot answer",
            "unable to answer",
            "not discussed in",
            "does not contain",
            "no information about",
            "not mentioned in",
        ]
        lower = answer.lower()
        return any(phrase in lower for phrase in abstention_phrases)
    
    def _judge_faithfulness(self, answer: str, contexts: list[str]) -> float:
        """Use LLM to judge faithfulness."""
        context_text = '\n---\n'.join(contexts[:5])
        prompt = (
            "Rate how faithful the following ANSWER is to the provided CONTEXT. "
            "A faithful answer only contains information that can be found in or directly inferred from the context.\n\n"
            f"CONTEXT:\n{context_text}\n\n"
            f"ANSWER:\n{answer}\n\n"
            "Score (0.0 to 1.0): "
        )
        return self._parse_score(self.llm.invoke(prompt))
    
    def _judge_relevance(self, question: str, answer: str) -> float:
        """Use LLM to judge answer relevance to the question."""
        prompt = (
            "Rate how relevant the ANSWER is to the QUESTION (0.0 to 1.0).\n\n"
            f"QUESTION: {question}\n\nANSWER: {answer}\n\nScore: "
        )
        return self._parse_score(self.llm.invoke(prompt))
    
    def _judge_correctness(self, answer: str, reference: str) -> float:
        """Use LLM to judge answer factual correctness vs reference."""
        prompt = (
            "Rate the factual correctness of ANSWER compared to REFERENCE (0.0 to 1.0).\n\n"
            f"REFERENCE: {reference}\n\nANSWER: {answer}\n\nScore: "
        )
        return self._parse_score(self.llm.invoke(prompt))
    
    def _parse_score(self, response: Any) -> float:
        """Parse float score from LLM output."""
        text = response.content if hasattr(response, 'content') else str(response)
        match = re.search(r'([\d.]+)', text.strip())
        if match:
            score = float(match.group(1))
            return min(max(score, 0.0), 1.0)
        return 0.5
