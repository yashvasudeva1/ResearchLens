from src.core.config import get_settings


settings = get_settings()


def create_llm():

    if settings.llm_provider == "groq":

        from langchain_groq import ChatGroq

        if not settings.groq_api_key:

            raise RuntimeError(
                "GROQ_API_KEY is not configured."
            )

        return ChatGroq(
            api_key=settings.groq_api_key,
            model=settings.llm_model,
            temperature=0,
        )

    if settings.llm_provider == "openai":

        from langchain_openai import (
            ChatOpenAI,
        )

        if not settings.openai_api_key:

            raise RuntimeError(
                "OPENAI_API_KEY is not configured."
            )

        return ChatOpenAI(
            api_key=settings.openai_api_key,
            model=settings.llm_model,
            temperature=0,
        )

    raise ValueError(
        f"Unsupported LLM provider: "
        f"{settings.llm_provider}"
    )