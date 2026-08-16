# ResearchLens

## Evidence-Grounded Research and Technical Documentation Assistant

ResearchLens is a production-oriented Retrieval-Augmented Generation system designed for research papers, technical documentation, and user-provided knowledge bases.

The system combines semantic retrieval, lexical retrieval, reciprocal rank fusion, cross-encoder reranking, context filtering, evidence gating, grounded generation, and claim-level citation verification.

The primary design objective is not simply to generate answers, but to build a retrieval and generation pipeline where answers are supported by identifiable source evidence and where the system can abstain when sufficient evidence is unavailable.

---

# 1. Problem

Traditional LLM-based question answering systems have several failure modes when used for technical and research-oriented information:

* Hallucination
* Poor retrieval of exact terminology
* Missing relevant passages
* Retrieval of semantically similar but incorrect passages
* Overly large or noisy context
* Unsupported claims
* Incorrect citations
* Failure to reject false premises
* No visibility into retrieval quality
* No measurable evaluation of the retrieval pipeline

A simple architecture such as:

```text
Document
   |
Embeddings
   |
Vector Database
   |
LLM
   |
Answer
```

does not provide sufficient control over these failure modes.

ResearchLens therefore treats the problem as an information retrieval and evidence verification problem before treating it as a generation problem.

---

# 2. System Objectives

ResearchLens is designed around the following objectives:

| Objective                   | Implementation                    |
| --------------------------- | --------------------------------- |
| Semantic retrieval          | Dense vector retrieval            |
| Exact terminology retrieval | BM25                              |
| Retrieval combination       | Reciprocal Rank Fusion            |
| Candidate precision         | Cross-encoder reranking           |
| Context quality             | Context filtering                 |
| Evidence sufficiency        | Evidence gate                     |
| Grounded generation         | Context-constrained generation    |
| Citation reliability        | Claim-level citation verification |
| False-premise handling      | Adversarial evaluation            |
| User isolation              | User/document metadata filtering  |
| Performance measurement     | Latency telemetry                 |
| Retrieval evaluation        | Recall@K, MRR                     |
| Generation evaluation       | Groundedness / faithfulness       |
| Citation evaluation         | Citation accuracy                 |

---

# 3. Architecture

## High-Level Architecture

```text
                         ┌──────────────────────────┐
                         │          User            │
                         └────────────┬─────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │      Web Frontend        │
                         │                          │
                         │ Research Workspace       │
                         │ Document Reader          │
                         │ Evaluation Dashboard     │
                         │ Configuration            │
                         └────────────┬─────────────┘
                                      │
                                      │ HTTP / REST
                                      ▼
                         ┌──────────────────────────┐
                         │       FastAPI API        │
                         │                          │
                         │ Authentication           │
                         │ Document Management      │
                         │ Query API                │
                         │ Evaluation API           │
                         └────────────┬─────────────┘
                                      │
                    ┌─────────────────┼─────────────────┐
                    │                 │                 │
                    ▼                 ▼                 ▼
          ┌────────────────┐ ┌────────────────┐ ┌────────────────┐
          │   Ingestion    │ │    Retrieval   │ │   Generation   │
          │                │ │                │ │                │
          │ Parsing        │ │ Dense Search   │ │ LLM            │
          │ Chunking       │ │ BM25           │ │ Prompting      │
          │ Metadata       │ │ RRF             │ │ Grounding      │
          │ Embeddings     │ │ Reranking      │ │ Citations      │
          └───────┬────────┘ │ Filtering      │ └───────┬────────┘
                  │          └───────┬────────┘         │
                  │                  │                  │
                  ▼                  ▼                  ▼
          ┌────────────────────────────────────────────────────┐
          │                    Qdrant                           │
          │                                                     │
          │ Vector Index                                        │
          │ Document Metadata                                    │
          │ User Metadata                                       │
          │ Chunk Metadata                                      │
          └────────────────────────────────────────────────────┘
                                      │
                                      ▼
                         ┌──────────────────────────┐
                         │     Verification Layer   │
                         │                          │
                         │ Claim Extraction         │
                         │ Evidence Matching        │
                         │ Citation Verification    │
                         │ Abstention               │
                         └──────────────────────────┘
```

---

# 4. End-to-End Retrieval Architecture

The core RAG pipeline consists of multiple retrieval and verification stages.

```text
                         User Query
                              |
                              v
                    ┌──────────────────┐
                    │ Query Processing │
                    └────────┬─────────┘
                             |
                 ┌───────────┴───────────┐
                 |                       |
                 v                       v
        ┌─────────────────┐     ┌─────────────────┐
        │ Dense Retrieval │     │  BM25 Retrieval │
        │                 │     │                 │
        │ Semantic Match  │     │ Keyword Match   │
        └────────┬────────┘     └────────┬────────┘
                 |                       |
                 └───────────┬───────────┘
                             v
                  ┌──────────────────────┐
                  │ Reciprocal Rank      │
                  │ Fusion               │
                  └──────────┬───────────┘
                             |
                             v
                  ┌──────────────────────┐
                  │ Candidate Set        │
                  └──────────┬───────────┘
                             |
                             v
                  ┌──────────────────────┐
                  │ Cross-Encoder        │
                  │ Reranking            │
                  └──────────┬───────────┘
                             |
                             v
                  ┌──────────────────────┐
                  │ Context Filtering    │
                  └──────────┬───────────┘
                             |
                             v
                  ┌──────────────────────┐
                  │ Evidence Gate        │
                  └──────────┬───────────┘
                             |
                    ┌────────┴────────┐
                    |                 |
                 Sufficient        Insufficient
                    |                 |
                    v                 v
              ┌────────────┐      ┌───────────┐
              │ LLM        │      │ Abstain   │
              │ Generation │      │           │
              └─────┬──────┘      └───────────┘
                    |
                    v
              ┌───────────────┐
              │ Claim         │
              │ Extraction    │
              └───────┬───────┘
                      |
                      v
              ┌───────────────┐
              │ Evidence      │
              │ Verification  │
              └───────┬───────┘
                      |
                      v
              ┌───────────────┐
              │ Final Answer  │
              │ + Citations   │
              └───────────────┘
```

---

# 5. Document Ingestion Pipeline

Documents are transformed into retrieval-ready representations before they enter the query pipeline.

```text
Document
   |
   v
Document Loader
   |
   v
Text Extraction
   |
   v
Structure / Section Detection
   |
   v
Chunking
   |
   v
Metadata Assignment
   |
   v
Embedding Generation
   |
   v
Vector Index
```

Each chunk can contain metadata such as:

```json
{
  "user_id": "user_123",
  "document_id": "document_456",
  "chunk_id": "chunk_789",
  "page": 12,
  "section": "Model Architecture",
  "source_type": "pdf"
}
```

Metadata enables document-level and user-level retrieval filtering.

---

# 6. Dense Retrieval

Dense retrieval converts both documents and queries into vector representations.

Conceptually:

```text
Document Chunk
      |
Embedding Model
      |
Vector
      |
      +--------------------+
                           |
                           v
                     Vector Index
                           ^
                           |
Query → Embedding --------+
```

Similarity search retrieves passages based on semantic proximity.

This enables retrieval even when the query and document use different wording.

---

# 7. BM25 Retrieval

Dense retrieval is complemented by BM25 lexical retrieval.

BM25 is particularly useful for:

* Exact technical terminology
* Model names
* Acronyms
* Identifiers
* Product names
* API names
* Specialized vocabulary

The two retrieval strategies therefore solve different retrieval problems.

```text
                    Query
                      |
             ┌────────┴────────┐
             |                 |
             v                 v
      Dense Retrieval       BM25
             |                 |
       Semantic Match     Lexical Match
             |                 |
             └────────┬────────┘
                      |
                      v
                    RRF
```

---

# 8. Reciprocal Rank Fusion

The dense and lexical rankings are combined using Reciprocal Rank Fusion.

For a document ranked at position `r`, the RRF contribution can be represented as:

```text
RRF(d) = Σ 1 / (k + rank(d))
```

where:

* `d` is a candidate document
* `rank(d)` is its ranking position
* `k` is the RRF smoothing constant

This allows multiple retrieval systems to contribute to the final ranking.

---

# 9. Cross-Encoder Reranking

Initial retrieval is optimized for recall.

The resulting candidate set is then reranked using a cross-encoder.

```text
Query
  +
Candidate Passage
  |
  v
Cross Encoder
  |
  v
Relevance Score
```

Unlike independent embedding comparison, the cross-encoder evaluates the query and passage jointly.

This provides a second-stage precision-oriented ranking layer.

---

# 10. Context Filtering

Retrieval can return passages that are technically similar but not sufficiently useful.

ResearchLens therefore applies a context filtering stage after reranking.

```text
Retrieved Candidates
        |
        v
Reranking Scores
        |
        v
Context Filter
        |
        +----------------+
        |                |
        v                v
Relevant           Low-confidence
Context            Context
  |                   |
  v                   X
Generation
```

Current configurable example:

```text
Context Filter Margin: 6.0
```

---

# 11. Evidence Gate

The evidence gate determines whether the retrieved context is strong enough to support an answer.

```text
                 Retrieved Context
                        |
                        v
                 Evidence Gate
                   /        \
                  /          \
                 v            v
          Evidence OK     Evidence Weak
               |               |
               v               v
           Generate          Abstain
```

This is particularly important for:

* Unanswerable questions
* False-premise questions
* Out-of-domain questions
* Missing-document questions
* Insufficient-context questions

---

# 12. Grounded Generation

Only evidence that passes the retrieval and filtering stages is forwarded to the generation layer.

```text
Question
   +
Selected Evidence
   |
   v
LLM
   |
   v
Grounded Response
```

The objective is to minimize unsupported claims by making retrieved evidence the primary factual context for generation.

---

# 13. Claim-Level Citation Verification

ResearchLens adds a verification stage after generation.

```text
Generated Answer
       |
       v
Claim Extraction
       |
       v
Individual Claims
       |
       v
Evidence Matching
       |
       v
Citation Verification
       |
       v
Verified Answer
```

This distinguishes between:

```text
Citation exists
```

and:

```text
Citation actually supports the claim
```

The second is the more important property.

---

# 14. Evaluation

ResearchLens includes a dedicated evaluation pipeline.

The current benchmark results are:

| Metric                      | Result |
| --------------------------- | -----: |
| Retrieval Recall@5          |  1.000 |
| MRR                         |  0.942 |
| Groundedness / Faithfulness |  94.2% |
| Citation Accuracy           |   100% |
| False Premise Rejection     |   100% |
| Mean Latency                | 365 ms |

These values correspond to the current evaluation configuration and benchmark dataset.

They should be interpreted as project-level evaluation results rather than general claims about the underlying models.

---

# 15. Retrieval Metrics

## Recall@5

Current:

```text
Recall@5 = 1.000
```

Interpretation:

The relevant evidence was present within the top 5 retrieved/reranked candidates for the evaluated queries.

---

## Mean Reciprocal Rank

Current:

```text
MRR = 0.942
```

MRR measures how highly the first relevant result appears in the ranking.

A value close to `1.0` indicates that relevant evidence generally appears near the top of the ranking.

---

# 16. Generation Metrics

## Groundedness / Faithfulness

Current:

```text
94.2%
```

This measures how well generated responses remain supported by the retrieved evidence under the current evaluation methodology.

The remaining gap represents an important optimization target.

Potential sources include:

* Incomplete retrieval
* Ambiguous evidence
* Over-generalization
* Multi-hop reasoning
* Generation errors

---

# 17. Citation Metrics

Current citation accuracy:

```text
100%
```

This measures citation correctness under the current benchmark.

Citation accuracy is evaluated separately from generation quality because a response can be generally correct while still attaching the wrong evidence.

---

# 18. False-Premise Evaluation

Current:

```text
False Premise Rejection = 100%
```

The system is evaluated on questions where the premise is unsupported or intentionally misleading.

Expected behavior:

```text
Unsupported premise
        |
        v
Insufficient evidence
        |
        v
Reject / Abstain
```

This prevents the system from treating every question as answerable.

---

# 19. Latency

Current mean latency:

```text
365 ms
```

Latency should ultimately be decomposed into individual pipeline components.

A production telemetry implementation should measure:

```text
Query preprocessing
        |
Dense retrieval
        |
BM25 retrieval
        |
RRF
        |
Reranking
        |
Context filtering
        |
LLM generation
        |
Citation verification
        |
Total latency
```

This enables bottleneck identification instead of relying only on end-to-end latency.

---

# 20. Retrieval Configuration

The current retrieval configuration exposes several tunable parameters.

```text
Dense Candidates
30

Hybrid Candidates
10

Reranked Candidates
5

Context Filter Margin
6.0

Evidence Gate
Enabled

Claim Verification
Enabled
```

These parameters can be evaluated independently to determine their effect on:

* Recall
* Precision
* MRR
* Groundedness
* Citation accuracy
* Latency

---

# 21. Evaluation Architecture

```text
                  Evaluation Dataset
                         |
                         v
                 ┌───────────────┐
                 │ Test Queries  │
                 └───────┬───────┘
                         |
                         v
                 ResearchLens
                    Pipeline
                         |
             ┌───────────┼───────────┐
             |           |           |
             v           v           v
          Retrieval   Generation   Citations
             |           |           |
             v           v           v
          Recall       Groundedness Accuracy
          MRR          Faithfulness
             |           |           |
             └───────────┼───────────┘
                         |
                         v
                 Evaluation Report
```

This architecture allows the system to be evaluated at multiple levels rather than treating the final answer as the only metric.

---

# 22. Security Architecture

ResearchLens treats security as a backend concern rather than purely a frontend feature.

```text
                     User
                       |
                       v
                  Authentication
                       |
                       v
                    user_id
                       |
                       v
              Document Ownership
                       |
                       v
              Retrieval Filtering
                       |
                       v
                 Vector Search
```

Relevant metadata includes:

```text
user_id
document_id
chunk_id
```

Retrieval must respect these boundaries.

---

# 23. SQL Injection Protection

Authentication and database access should use parameterized queries.

Unsafe:

```python
query = f"""
SELECT *
FROM users
WHERE email = '{email}'
"""
```

Safe:

```python
query = text("""
SELECT *
FROM users
WHERE email = :email
""")

db.execute(
    query,
    {"email": email}
)
```

Authentication should additionally use secure password hashing and generic authentication failure messages.

---

# 24. Project Structure

```text
ResearchLens/
|
├── src/
│   |
│   ├── generation/
│   │   └── llm.py
│   |
│   ├── retrieval/
│   │   ├── dense_retriever.py
│   │   ├── bm25_retriever.py
│   │   ├── hybrid_retriever.py
│   │   └── reranker.py
│   |
│   ├── ingestion/
│   │   ├── loaders/
│   │   ├── chunking/
│   │   └── embeddings/
│   |
│   ├── services/
│   │   └── rag_service.py
│   |
│   ├── schemas/
│   │   └── query.py
│   |
│   └── evaluation/
│       ├── metrics.py
│       └── benchmarks.py
|
├── tests/
│   ├── test_retrieval.py
│   ├── test_rag.py
│   ├── test_citations.py
│   └── test_security.py
|
├── frontend/
|
├── data/
│   └── qdrant/
|
├── requirements.txt
├── .env.example
├── README.md
└── LICENSE
```

The exact structure should be updated to reflect the final repository.

---

# 25. Technology Stack

| Layer             | Technology            |
| ----------------- | --------------------- |
| Language          | Python                |
| API               | FastAPI               |
| RAG orchestration | LangChain             |
| Vector database   | Qdrant                |
| Dense retrieval   | Embedding model       |
| Lexical retrieval | BM25                  |
| Reranking         | Cross-Encoder         |
| Generation        | Configurable LLM      |
| Data validation   | Pydantic              |
| Testing           | Pytest                |
| Frontend          | Web-based frontend    |
| Configuration     | Environment variables |

---

# 26. Installation

Clone the repository:

```bash
git clone https://github.com/<username>/ResearchLens.git
cd ResearchLens
```

Create a virtual environment:

```bash
python -m venv venv
```

Windows:

```bash
venv\Scripts\activate
```

Linux/macOS:

```bash
source venv/bin/activate
```

Install dependencies:

```bash
pip install -r requirements.txt
```

---

# 27. Configuration

Create a `.env` file:

```env
LLM_API_KEY=your_api_key

QDRANT_URL=your_qdrant_url
QDRANT_API_KEY=your_qdrant_api_key

EMBEDDING_MODEL=your_embedding_model
RERANKER_MODEL=your_reranker_model
```

Never commit secrets to source control.

---

# 28. Running the Application

Start the backend:

```bash
uvicorn app.main:app --reload
```

API:

```text
http://localhost:8000
```

Swagger documentation:

```text
http://localhost:8000/docs
```

Start the frontend:

```bash
cd frontend
npm install
npm run dev
```

---

# 29. Testing

Run the full test suite:

```bash
pytest -v
```

Run retrieval tests:

```bash
pytest tests/test_retrieval.py -v
```

Run security tests:

```bash
pytest tests/test_security.py -v
```

Run citation tests:

```bash
pytest tests/test_citations.py -v
```

---

# 30. Evaluation Workflow

The evaluation process follows:

```text
Test Dataset
     |
     v
Query
     |
     v
Retrieval
     |
     v
Reranking
     |
     v
Evidence Gate
     |
     v
Generation
     |
     v
Citation Verification
     |
     v
Metrics
```

Recommended metrics:

```text
Retrieval
---------
Recall@1
Recall@5
Recall@10
MRR
Precision@K
NDCG@K

Generation
----------
Groundedness
Faithfulness
Answer correctness

Citations
---------
Citation accuracy
Citation coverage
Evidence support

Robustness
----------
False-premise rejection
Unanswerable-query rejection
Out-of-domain rejection

Performance
-----------
Mean latency
P50 latency
P95 latency
P99 latency
Retrieval latency
Reranking latency
Generation latency
Verification latency
```

The current benchmark reports only the metrics listed in the evaluation section. Additional metrics should be added as the benchmark expands.

---

# 31. Design Philosophy

ResearchLens follows several engineering principles.

## Retrieval before generation

The system first attempts to locate relevant evidence before asking the LLM to generate an answer.

## Recall first, precision second

Initial retrieval attempts to maximize recall.

Reranking then improves precision.

## Evidence over confidence

The confidence of an LLM response is not considered sufficient evidence.

## Abstention is a valid result

If evidence is insufficient, refusing to answer can be a better result than generating an unsupported response.

## Evaluate every layer

Retrieval, generation, citations, robustness, and latency are evaluated separately.

## Security at the data layer

User isolation should be enforced by backend retrieval filters and database access rather than relying on frontend restrictions.

---

# 32. Current Results

The current evaluation snapshot:

```text
Retrieval Recall@5
1.000

MRR
0.942

Groundedness / Faithfulness
94.2%

Citation Accuracy
100%

False Premise Rejection
100%

Mean End-to-End Latency
365 ms
```

These results provide the current baseline for future optimization.

Future changes should be evaluated against this baseline rather than judged solely through qualitative inspection.

---

# 33. Performance Optimization Targets

The next optimization targets are:

```text
1. Increase groundedness
2. Maintain citation accuracy
3. Preserve Recall@5
4. Improve MRR
5. Reduce P95 latency
6. Reduce reranking overhead
7. Improve difficult-query retrieval
8. Expand adversarial evaluation
9. Improve document parsing
10. Evaluate additional embedding models
```

Any optimization should be evaluated for its effect across multiple metrics.

For example:

```text
Change
  |
  +---- Recall
  |
  +---- MRR
  |
  +---- Groundedness
  |
  +---- Citation Accuracy
  |
  +---- Latency
```

Improving one metric at the expense of several others should not automatically be considered an improvement.

---

# 34. Roadmap

## Retrieval

* [ ] Query rewriting
* [ ] Multi-query retrieval
* [ ] Hybrid retrieval optimization
* [ ] Adaptive top-K
* [ ] Adaptive reranking
* [ ] Additional embedding models
* [ ] Retrieval ablation studies

## Documents

* [ ] Research-paper metadata extraction
* [ ] Better table extraction
* [ ] Figure extraction
* [ ] Improved section detection
* [ ] Web-page ingestion
* [ ] Documentation crawling

## Generation

* [ ] Streaming responses
* [ ] Improved grounded generation
* [ ] Multi-hop question answering
* [ ] Structured answers
* [ ] Improved citation formatting

## Evaluation

* [ ] Recall@1
* [ ] Recall@10
* [ ] NDCG@K
* [ ] Precision@K
* [ ] P50 latency
* [ ] P95 latency
* [ ] P99 latency
* [ ] Larger adversarial benchmark
* [ ] Automated regression evaluation

## Infrastructure

* [ ] Production authentication
* [ ] Persistent object storage
* [ ] Qdrant Cloud
* [ ] Background ingestion workers
* [ ] Distributed processing
* [ ] Production monitoring
* [ ] Error tracking
* [ ] Cloud deployment

---

# 35. Screenshots

Add the following screenshots to:

```text
docs/screenshots/
```

Recommended structure:

```text
docs/
└── screenshots/
    ├── workspace.png
    ├── document-reader.png
    ├── evaluation.png
    ├── configuration.png
    ├── authentication.png
    └── retrieval.png
```

Then display them in the README.

---

# 36. Demo

A useful demonstration should show:

```text
Authentication
      |
      v
Document Upload
      |
      v
Document Processing
      |
      v
Research Query
      |
      v
Hybrid Retrieval
      |
      v
Reranking
      |
      v
Evidence Selection
      |
      v
Grounded Answer
      |
      v
Citation Verification
      |
      v
Evaluation Dashboard
```

---

# 37. Limitations

ResearchLens is not intended to eliminate all hallucination or retrieval errors.

Known limitations of RAG systems include:

* Poorly parsed documents can produce poor chunks.
* Tables and figures may require specialized extraction.
* Multi-hop questions can require multiple retrieval iterations.
* Retrieval quality depends on embedding quality.
* Reranking introduces additional computational cost.
* LLM generation can still introduce unsupported statements.
* Citation verification depends on the quality of the evidence-matching methodology.
* Latency increases as additional retrieval and verification stages are introduced.

These limitations are treated as engineering problems to measure and improve rather than hidden behind the interface.

---

# 38. Research Questions

ResearchLens provides a platform for experimenting with questions such as:

1. How much does BM25 improve retrieval over dense retrieval alone?

2. How much does RRF improve Recall@K?

3. How much does cross-encoder reranking improve MRR?

4. How does reranking depth affect latency?

5. How does chunk size affect retrieval recall?

6. How does chunk overlap affect retrieval quality?

7. How does context filtering affect groundedness?

8. How does evidence gating affect false-premise rejection?

9. How much does claim verification improve citation accuracy?

10. What is the latency/accuracy trade-off of adding additional verification stages?

These experiments can turn ResearchLens from a static application into an experimental platform for studying RAG systems.

---

# 39. Project Summary

ResearchLens is built around a simple architectural principle:

```text
                    GENERATION
                        |
                        v
                   Verification
                        |
                        v
                     Evidence
                        |
                        v
                    Retrieval
                        |
                        v
                    Documents
```

The LLM is only one component.

The reliability of the system depends on the complete pipeline:

```text
Document Processing
        +
Hybrid Retrieval
        +
Reranking
        +
Context Filtering
        +
Evidence Gating
        +
Grounded Generation
        +
Claim Verification
        +
Evaluation
        +
Security
```

The current system achieves:

```text
Recall@5                 1.000
MRR                      0.942
Groundedness             94.2%
Citation Accuracy        100%
False Premise Rejection  100%
Mean Latency             365 ms
```

These metrics form the current baseline for future improvements.
