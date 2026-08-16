from typing import Optional

from src.retrieval.user_search import (
    UserDocumentSearcher,
)

from src.retrieval.hybrid_search import (
    HybridSearcher,
)

from src.retrieval.reranker import (
    DocumentReranker,
)

from src.generation.grounded_answer import (
    GroundedAnswerGenerator,
)


class UserRAGPipeline:

    def __init__(
        self,
        qdrant_client,
        embedding_model,
        llm,
        collection_name=(
            "researchlens_documents"
        ),
    ):

        dense_searcher = (
            UserDocumentSearcher(
                qdrant_client=qdrant_client,
                embedding_model=embedding_model,
                collection_name=collection_name,
            )
        )

        self.hybrid_searcher = (
            HybridSearcher(
                dense_searcher=dense_searcher
            )
        )

        self.reranker = (
            DocumentReranker()
        )

        self.generator = (
            GroundedAnswerGenerator(
                llm=llm
            )
        )

    def answer(
        self,
        question: str,
        user_id: str,
        document_id: Optional[str] = None,
    ):

        hybrid_results = (
            self.hybrid_searcher.search(
                query=question,
                user_id=user_id,
                document_id=document_id,
                dense_k=30,
                final_k=10,
            )
        )

        reranked_results = (
            self.reranker.rerank(
                query=question,
                documents=hybrid_results,
                top_k=5,
            )
        )

        result = self.generator.answer(
            question=question,
            contexts=reranked_results,
        )

        result["retrieval"] = {
            "dense_candidates": len(
                hybrid_results
            ),
            "reranked_candidates": len(
                reranked_results
            ),
            "contexts": [
                {
                    "document": item.get(
                        "document_name"
                    ),
                    "page": item.get(
                        "page"
                    ),
                    "chunk": item.get(
                        "chunk_index"
                    ),
                    "dense_score": item.get(
                        "dense_score"
                    ),
                    "bm25_score": item.get(
                        "bm25_score"
                    ),
                    "hybrid_score": item.get(
                        "hybrid_score"
                    ),
                    "reranker_score": item.get(
                        "reranker_score"
                    ),
                }
                for item in reranked_results
            ],
        }

        return result