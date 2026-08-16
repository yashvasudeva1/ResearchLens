from fastapi import APIRouter, Depends, HTTPException, status

from src.core.security import get_current_user
from src.generation.llm import create_llm
from src.services.rag_service import RAGService
from src.schemas.query import QueryRequest, QueryResponse

router = APIRouter(prefix="/query", tags=["query"])

# Lazily create the LLM client and RAG service to avoid
# import-time side effects (API key validation, Qdrant lock)
_rag_service = None

def _get_rag_service() -> RAGService:
    global _rag_service
    if _rag_service is None:
        _rag_service = RAGService(llm=create_llm())
    return _rag_service

@router.post("", response_model=QueryResponse)
def query_documents(
    request: QueryRequest,
    user_id: str = Depends(get_current_user),
):
    try:
        rag = _get_rag_service()
        
        result = rag.query(
            question=request.question,
            user_id=user_id,
            document_id=request.document_id,
            verify_citations=request.verify_citations,
        )
        
        return QueryResponse(**result)
        
    except Exception as error:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=str(error),
        )