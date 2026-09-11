from typing import Any

from pydantic import BaseModel, Field


class GISResult(BaseModel):
    image_width: int | None = None
    image_height: int | None = None
    image_format: str | None = None
    image_mode: str | None = None


class ServiceResult(BaseModel):
    status: str
    result: Any = None
    confidence: float | None = None
    evidence: list[Any] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)


class AnalysisData(BaseModel):
    task: str
    land_cover: dict[str, Any] = Field(default_factory=dict)
    vegetation: dict[str, Any] = Field(default_factory=dict)
    gis: GISResult
    ai: ServiceResult
    vis: ServiceResult
    geospatial: dict[str, Any] = Field(default_factory=dict)


class AnalysisResponse(BaseModel):
    success: bool
    answer: str
    analysis: AnalysisData
    metadata: dict[str, Any]