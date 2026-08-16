from src.generation.grounded_answer import (
    GroundedAnswerGenerator,
)


class FakeLLM:

    def invoke(self, prompt):

        class Response:
            content = (
                "BERT is a transformer-based "
                "language model. [Source 1]"
            )

        return Response()


def test_grounded_generation():

    generator = (
        GroundedAnswerGenerator(
            llm=FakeLLM(),
            min_evidence_score=0.20,
        )
    )

    contexts = [
        {
            "text": (
                "BERT is based on "
                "transformers."
            ),
            "document_name": "test.pdf",
            "page": 2,
            "chunk_id": "chunk_1",
            "reranker_score": 1.5,
        }
    ]

    result = generator.answer(
        question="What is BERT?",
        contexts=contexts,
    )

    assert result["grounded"] is True
    assert result["citations"]
    assert "BERT" in result["answer"]


def test_empty_evidence():

    generator = (
        GroundedAnswerGenerator(
            llm=FakeLLM()
        )
    )

    result = generator.answer(
        question="Who founded OpenAI?",
        contexts=[],
    )

    assert result["grounded"] is False