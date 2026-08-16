"""Application-scoped ML model manager.

Loads SentenceTransformer and CrossEncoder once per process.
All request handlers reuse the same model instances.
"""
from functools import lru_cache
import logging

from sentence_transformers import SentenceTransformer, CrossEncoder

from src.core.config import get_settings

logger = logging.getLogger(__name__)


@lru_cache
def get_embedding_model() -> SentenceTransformer:
    settings = get_settings()
    logger.info("Loading embedding model: %s", settings.embedding_model)
    model = SentenceTransformer(settings.embedding_model)
    logger.info("Embedding dimension: %d", model.get_embedding_dimension())
    return model


@lru_cache
def get_reranker_model() -> CrossEncoder:
    settings = get_settings()
    logger.info("Loading reranker model: %s", settings.reranker_model)
    model = CrossEncoder(settings.reranker_model)
    return model
