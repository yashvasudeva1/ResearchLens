from typing import Dict, List, Optional

from rank_bm25 import BM25Okapi

from src.retrieval.user_search import (
    UserDocumentSearcher,
)


class HybridSearcher:

    def __init__(
        self,
        dense_searcher: UserDocumentSearcher,
    ):
        self.dense_searcher = dense_searcher

    @staticmethod
    def _tokenize(text: str) -> List[str]:

        return (
            text.lower()
            .replace("\n", " ")
            .split()
        )

    def search(
        self,
        query: str,
        user_id: str,
        document_id: Optional[str] = None,
        dense_k: int = 30,
        final_k: int = 10,
    ) -> List[Dict]:

        dense_results = self.dense_searcher.search(
            query=query,
            user_id=user_id,
            document_id=document_id,
            top_k=dense_k,
        )

        if not dense_results:
            return []

        documents = [
            result["text"]
            for result in dense_results
        ]

        tokenized_documents = [
            self._tokenize(doc)
            for doc in documents
        ]

        bm25 = BM25Okapi(
            tokenized_documents
        )

        query_tokens = self._tokenize(
            query
        )

        bm25_scores = bm25.get_scores(
            query_tokens
        )

        dense_scores = [
            result["dense_score"]
            for result in dense_results
        ]

        dense_normalized = (
            self._normalize_scores(
                dense_scores
            )
        )

        bm25_normalized = (
            self._normalize_scores(
                bm25_scores.tolist()
            )
        )

        combined = []

        for i, result in enumerate(
            dense_results
        ):

            hybrid_score = (
                0.65 * dense_normalized[i]
                +
                0.35 * bm25_normalized[i]
            )

            result = dict(result)

            result["bm25_score"] = float(
                bm25_scores[i]
            )

            result["hybrid_score"] = float(
                hybrid_score
            )

            combined.append(result)

        combined.sort(
            key=lambda x: x["hybrid_score"],
            reverse=True,
        )

        return combined[:final_k]

    @staticmethod
    def _normalize_scores(
        scores: List[float],
    ) -> List[float]:

        if not scores:
            return []

        minimum = min(scores)
        maximum = max(scores)

        if maximum == minimum:
            return [1.0] * len(scores)

        return [
            (score - minimum)
            / (maximum - minimum)
            for score in scores
        ]