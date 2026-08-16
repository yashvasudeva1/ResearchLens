# ResearchLens Evaluation

The evaluation layer measures the RAG system independently from the application UI.

## Retrieval

- Recall@1
- Recall@3
- Recall@5
- Recall@10
- MRR
- NDCG@K
- Hit Rate

## Generation

- Faithfulness
- Answer Relevance
- Answer Correctness

## Grounding

- Citation Accuracy
- Citation Completeness
- Unsupported Claim Rate
- Abstention Accuracy

## Performance

- P50 latency
- P95 latency
- Embedding latency
- Retrieval latency
- Reranking latency
- Generation latency
- Total latency
- Token usage

The benchmark dataset is stored in `dataset.json`.

Do not modify expected answers after seeing model results.
The benchmark should remain a fixed evaluation set.