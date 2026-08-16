# Evaluation Framework

This directory contains the evaluation framework for the ResearchLens RAG application.

## Overview

The evaluation suite comprehensively tests the system on three major fronts:
1. **Retrieval Quality**: Ensuring the correct information is found.
2. **Generation Quality**: Ensuring the model uses the information properly.
3. **Grounding Quality**: Ensuring all claims made by the model are verifiable.

## Running the Evaluation

1. Start by uploading the test document (e.g. `test.pdf`) using the application API and note its generated `document_id`.
2. Set the environment variables:
   ```bash
   set EVAL_DOCUMENT_ID=<your-doc-id>
   set EVAL_USER_ID=<your-user-id>
   ```
3. Run the evaluation script:
   ```bash
   python -m evaluation.run_evaluation
   ```

## Metrics Explanation

### Retrieval Metrics
- **Recall@K**: Proportion of expected pages retrieved in the top K results.
- **Precision@K**: Proportion of the top K results that are expected pages.
- **MRR (Mean Reciprocal Rank)**: How high up the first relevant result appears.
- **NDCG@K**: Normalized Discounted Cumulative Gain. Accounts for the position of relevant results.
- **Hit Rate**: Whether at least one relevant page was found in the results.

### Generation Metrics
- **Faithfulness**: How well the answer sticks to the provided context (LLM-as-judge).
- **Answer Relevance**: How well the answer addresses the user's question (LLM-as-judge).
- **Answer Correctness**: Factual correctness compared to a reference answer (LLM-as-judge).
- **Groundedness**: Overlap of substantive terms between the answer and the context.
- **Abstention Rate**: How often the system refuses to answer.

### Grounding Metrics
- **Citation Accuracy**: Percentage of citations that truly support the associated claim.
- **Citation Completeness**: Percentage of claims that have at least one citation.
- **Unsupported Claim Rate**: Percentage of claims without valid support in the text.
- **Abstention Accuracy**: How accurately the model refuses unanswerable queries.
- **False Answer Rate**: Answering queries when it should have abstained.
- **Over-Abstention Rate**: Refusing to answer when it should have answered.
