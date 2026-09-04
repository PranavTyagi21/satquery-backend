from pydantic import BaseModel
from typing import Any


class AnalysisResponse(BaseModel):
    success: bool
    answer: str
    analysis: dict[str, Any]
    metadata: dict[str, Any]