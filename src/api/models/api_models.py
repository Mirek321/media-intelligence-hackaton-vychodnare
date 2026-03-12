from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: str


class SourcesResponse(BaseModel):
    sources: str


class MediaSummaryRequest(BaseModel):
    topic: str
    country: str
    source: str
    limit: int


class MediaSummaryResponse(BaseModel):
    topic: str
    country: str
    source: str
    limit: int
