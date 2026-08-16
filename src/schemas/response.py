from pydantic import BaseModel, Field

class ErrorResponse(BaseModel):
    detail: str
    request_id: str | None = None

class HealthResponse(BaseModel):
    status: str
    service: str
    environment: str
