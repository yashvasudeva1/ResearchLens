import logging
import sys
import uuid
from contextvars import ContextVar

from src.core.config import get_settings

request_id_var: ContextVar[str] = ContextVar("request_id", default="")


class RequestIdFilter(logging.Filter):
    def filter(self, record):
        record.request_id = request_id_var.get("")
        return True


def configure_logging() -> None:
    settings = get_settings()
    level = logging.DEBUG if settings.debug else logging.INFO
    
    fmt = (
        "%(asctime)s | %(levelname)s | %(name)s | "
        "request_id=%(request_id)s | %(message)s"
    )
    
    handler = logging.StreamHandler(sys.stdout)
    handler.addFilter(RequestIdFilter())
    handler.setFormatter(logging.Formatter(fmt))
    
    root = logging.getLogger()
    root.setLevel(level)
    root.handlers.clear()
    root.addHandler(handler)
    
    # Suppress noisy third-party loggers
    for name in ["httpx", "httpcore", "urllib3", "qdrant_client", "sentence_transformers"]:
        logging.getLogger(name).setLevel(logging.WARNING)


def generate_request_id() -> str:
    return uuid.uuid4().hex[:12]