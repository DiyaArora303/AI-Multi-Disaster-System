from typing import Any, Dict, Optional
from pydantic import BaseModel, ConfigDict, Field


class PredictionResponse(BaseModel):
    disaster_type: str = Field(..., min_length=1, max_length=64)
    prediction: Optional[Any] = None
    probability: Optional[Any] = None
    severity: Optional[str] = Field(default=None, max_length=32)
    timestamp: Optional[str] = Field(default=None, max_length=64)


class AlertCreate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    disaster_type: str = Field(..., min_length=1, max_length=64)
    latitude: float = Field(..., ge=-90.0, le=90.0)
    longitude: float = Field(..., ge=-180.0, le=180.0)
    severity: str = Field(..., min_length=1, max_length=32)
    details: Optional[Dict[str, Any]] = None
    population: Optional[int] = Field(default=None, ge=0)
