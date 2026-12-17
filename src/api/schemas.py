from datetime import date as dt_date
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

AllowedState = Literal[
    "PA", "FL", "TN", "IN", "MO", "LA", "AZ", "NJ", "NV", "AB", "CA", "ID", "DE", "IL"
]


class HealthOut(BaseModel):
    status: str
    model_loaded: bool
    rows_count: int
    model_version: str


class GroupStatsOut(BaseModel):
    group: str
    count: int
    target_median: float
    target_mean: float
    missing_share: float


class FeatureImportanceOut(BaseModel):
    feature: str
    importance: float


class PredictIn(BaseModel):
    model_config = ConfigDict(extra="forbid")

    state: AllowedState
    business_stars: float = Field(ge=1.0, le=5.0)
    stars: int = Field(ge=1, le=5)
    useful: int = Field(ge=0, le=500)
    is_open: int = Field(ge=0, le=1)
    date: dt_date
    text: str = Field(min_length=15, max_length=5000)


class PredictOut(BaseModel):
    prediction: float
    model_version: str


class TimelinePointOut(BaseModel):
    period: str
    prediction: float


class TimelinePredictOut(BaseModel):
    year: int
    model_version: str
    points: list[TimelinePointOut]
