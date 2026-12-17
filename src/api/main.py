import logging
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Query, Request

from src.api import service
from src.api.schemas import (
    FeatureImportanceOut,
    GroupStatsOut,
    HealthOut,
    PredictIn,
    PredictOut,
    TimelinePredictOut,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
log = logging.getLogger("api.main")


@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="Yelp Popularity Prediction API",
    description="Сервис статистики по штатам и прогноза популярности заведений (review_count)",
    version="1.0.0",
    lifespan=lifespan,
)


@app.middleware("http")
async def log_requests(request: Request, call_next):
    t0 = time.perf_counter()
    response = await call_next(request)
    elapsed_ms = (time.perf_counter() - t0) * 1000
    log.info(
        "%s %s -> %d (%.1f ms)",
        request.method,
        request.url.path,
        response.status_code,
        elapsed_ms,
    )
    return response


@app.get("/health", response_model=HealthOut)
def health():
    return service.health()


@app.get("/groups/{name}/stats", response_model=GroupStatsOut)
def group_stats(name: str):
    stats = service.group_stats(name)
    if stats is None:
        raise HTTPException(
            status_code=404, detail=f"Группа '{name}' не найдена в витрине"
        )
    return stats


@app.get("/features/top", response_model=list[FeatureImportanceOut])
def top_features(limit: int = Query(default=10, ge=1, le=50)):
    return service.top_features(limit=limit)


@app.post("/predict", response_model=PredictOut)
def predict(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена, см. README, раздел «Данные»",
        )
    return service.predict(item)


@app.post("/predict/timeline", response_model=TimelinePredictOut)
def predict_timeline(item: PredictIn):
    if not service.model_ready():
        raise HTTPException(
            status_code=503,
            detail="Модель не загружена, см. README, раздел «Данные»",
        )
    return service.predict_timeline(item)
