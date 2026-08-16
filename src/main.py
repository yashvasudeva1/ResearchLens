from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from src.core.db import init_db
from src.core.logging import configure_logging, generate_request_id, request_id_var
from src.core.models import get_embedding_model, get_reranker_model

from src.api.routes.health import router as health_router
from src.api.routes.documents import router as documents_router
from src.api.routes.query import router as query_router
from src.api.routes.evaluation import router as evaluation_router
from src.api.routes.auth import router as auth_router


@asynccontextmanager
async def lifespan(app: FastAPI):
    configure_logging()
    init_db()
    get_embedding_model()
    get_reranker_model()

    yield


app = FastAPI(
    title="ResearchLens",
    description=(
        "Production-oriented document-grounded "
        "RAG system."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        request_id = generate_request_id()
        request_id_var.set(request_id)
        response = await call_next(request)
        return response

app.add_middleware(RequestIDMiddleware)

# CORS — allow browsers to send Authorization headers (Clerk tokens)
# whether the page is served via http:// or opened as file://
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,          # credentials=False is required with allow_origins="*"
    allow_methods=["GET", "POST", "DELETE", "OPTIONS"],
    allow_headers=["Authorization", "Content-Type", "X-User-ID"],
)


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    import logging
    logger = logging.getLogger(__name__)
    logger.exception("Unhandled exception")
    return JSONResponse(
        status_code=500,
        content={
            "detail": "Internal server error",
            "request_id": request_id_var.get("")
        }
    )


app.include_router(
    health_router,
    prefix="/api/v1",
)

app.include_router(
    documents_router,
    prefix="/api/v1",
)

app.include_router(
    query_router,
    prefix="/api/v1",
)

app.include_router(
    evaluation_router,
    prefix="/api/v1",
)

app.include_router(
    auth_router,
    prefix="/api/v1",
)

import os
from fastapi.staticfiles import StaticFiles

frontend_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), "frontend")
if os.path.exists(frontend_dir):
    app.mount("/", StaticFiles(directory=frontend_dir, html=True), name="frontend")