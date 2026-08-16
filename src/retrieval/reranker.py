from typing import Dict, List

from src.core.models import get_reranker_model


class DocumentReranker:

    def __init__(
        self,
        model_name: str = (
            "cross-encoder/ms-marco-MiniLM-L-6-v2"
        ),
    ):

        self.model_name = model_name
        # Defer model loading to first use via property
        self._model = None

    @property
    def model(self):
        if self._model is None:
            self._model = get_reranker_model()
        return self._model

    def rerank(
        self,
        query: str,
        documents: List[Dict],
        top_k: int = 5,
    ) -> List[Dict]:

        if not documents:
            return []

        pairs = [
            (
                query,
                document["text"]
            )
            for document in documents
        ]

        scores = self.model.predict(
            pairs
        )

        reranked = []

        for document, score in zip(
            documents,
            scores,
        ):

            document = dict(document)

            document["reranker_score"] = (
                float(score)
            )

            reranked.append(document)

        reranked.sort(
            key=lambda x: x[
                "reranker_score"
            ],
            reverse=True,
        )

        return reranked[:top_k]