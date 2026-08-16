from typing import Any

class GroundedAnswerGenerator:

    def __init__(self, llm, min_evidence_score: float = -5.0):
        self.llm = llm
        self.min_evidence_score = min_evidence_score

    def _build_context(self, contexts: list[dict[str, Any]]) -> str:
        sections = []
        for index, context in enumerate(contexts, start=1):
            sections.append(
                f"""
SOURCE {index}

Document:
{context.get("document_name", "Unknown")}

Page:
{context.get("page", "Unknown")}

Chunk:
{context.get("chunk_id", "Unknown")}

Content:
{context.get("text", "")}
"""
            )
        return "\n".join(sections)

    def _build_prompt(self, question: str, context: str, decision: str) -> str:
        if decision == "weak":
            instructions = (
                "The provided evidence is weakly relevant to the question. "
                "Provide a cautious answer, explicitly stating what information is available "
                "and what is missing. Do not make strong claims unless explicitly supported."
            )
        else:
            instructions = (
                "Answer the user's question ONLY using the provided document evidence. "
                "Do not use your pretrained knowledge to add facts that are not supported by the evidence."
            )

        return f"""
You are ResearchLens, a document-grounded research assistant.

{instructions}

If the evidence does not contain enough information to answer the question, say:
"I couldn't find enough reliable evidence in the uploaded documents to answer this question."

Every factual claim in your answer must be supported by one or more provided sources.
Cite sources using [Source N].

Question:
{question}

Document evidence:
{context}

Answer:
"""

    def answer(self, question: str, contexts: list[dict[str, Any]], evidence_decision: str = 'strong') -> dict[str, Any]:
        
        if evidence_decision == 'none' or not contexts:
            return {
                "answer": "I couldn't find enough reliable evidence in the uploaded documents to answer this question.",
                "citations": [],
                "grounded": False,
                "evidence_gate": "none",
                "confidence": 0.0,
            }

        context = self._build_context(contexts)
        prompt = self._build_prompt(question, context, evidence_decision)
        
        response = self.llm.invoke(prompt)
        
        answer = (
            response.content
            if hasattr(response, "content")
            else str(response)
        )

        citations = self._extract_citations(answer, contexts)

        return {
            "answer": answer,
            "citations": citations,
            "grounded": True,
            "evidence_gate": evidence_decision,
            "confidence": 0.85 if evidence_decision == 'strong' else 0.5,
        }

    def _extract_citations(self, answer: str, contexts: list[dict[str, Any]]) -> list[dict[str, Any]]:
        citations = []
        for index, context in enumerate(contexts, start=1):
            marker = f"[Source {index}]"
            if marker in answer:
                quote = context.get("text", "")[:200]
                citations.append({
                    "source_id": index,
                    "document_id": context.get("document_id", ""),
                    "document_name": context.get("document_name", ""),
                    "page": context.get("page"),
                    "chunk_id": context.get("chunk_id", ""),
                    "quote": quote,
                })
        return citations