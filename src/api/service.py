import json
import logging
from typing import Any

import joblib
import pandas as pd

from src.api import config
from src.api.schemas import (
    FeatureImportanceOut,
    GroupStatsOut,
    HealthOut,
    PredictIn,
    PredictOut,
    TimelinePointOut,
    TimelinePredictOut,
)
from src.features import build_api_features

log = logging.getLogger("api.service")


class AppState:
    df: pd.DataFrame | None = None
    model: Any = None
    importance: list[dict[str, Any]] = []
    state_counts: dict[str, int] = {}
    model_version: str = "hgb-api-v1.0"


_state = AppState()


def load() -> None:
    """Загружает витрину, модель и важности признаков один раз при старте сервиса."""
    _state.df = None
    _state.model = None
    _state.importance = []
    _state.state_counts = {}
    _state.model_version = config.get_model_version()

    features_path = config.get_features_path()
    if features_path.exists():
        _state.df = pd.read_parquet(features_path)
        if "state" in _state.df.columns and "state_records_count" in _state.df.columns:
            _state.state_counts = (
                _state.df.groupby("state", observed=True)["state_records_count"]
                .first()
                .astype(int)
                .to_dict()
            )
        log.info("Витрина загружена: %s (%d строк)", features_path, len(_state.df))
    else:
        log.warning("Файл витрины не найден: %s", features_path)

    model_path = config.get_model_path()
    if model_path.exists():
        _state.model = joblib.load(model_path)
        log.info("Модель загружена: %s", model_path)
    else:
        log.warning("Файл модели не найден: %s", model_path)

    imp_path = config.get_importance_path()
    if imp_path.exists():
        with open(imp_path, encoding="utf-8") as fh:
            _state.importance = json.load(fh)
        log.info("Важности признаков загружены: %d записей", len(_state.importance))
    else:
        log.warning("Файл важностей не найден: %s", imp_path)


def model_ready() -> bool:
    return _state.model is not None


def health() -> HealthOut:
    rows = int(len(_state.df)) if _state.df is not None else 0
    return HealthOut(
        status="ok",
        model_loaded=model_ready(),
        rows_count=rows,
        model_version=_state.model_version,
    )


def group_stats(name: str) -> GroupStatsOut | None:
    if _state.df is None or "state" not in _state.df.columns:
        return None

    group_name = name.strip().upper()
    sub = _state.df[_state.df["state"].astype(str) == group_name]
    if sub.empty:
        return None

    target = sub["review_count"]
    missing_share = float(sub.isna().mean().mean())
    return GroupStatsOut(
        group=group_name,
        count=int(len(sub)),
        target_median=round(float(target.median()), 2),
        target_mean=round(float(target.mean()), 2),
        missing_share=round(missing_share, 4),
    )


def top_features(limit: int = 10) -> list[FeatureImportanceOut]:
    items = _state.importance[:limit]
    return [
        FeatureImportanceOut(feature=it["feature"], importance=float(it["importance"]))
        for it in items
    ]


def predict(item: PredictIn) -> PredictOut:
    row = pd.DataFrame([item.model_dump()])
    X = build_api_features(row, state_counts=_state.state_counts)
    raw_pred = float(_state.model.predict(X)[0])
    return PredictOut(
        prediction=round(max(0.0, raw_pred), 2),
        model_version=_state.model_version,
    )


def predict_timeline(item: PredictIn) -> TimelinePredictOut:
    """Строит 12 прогнозов review_count по месяцам выбранного года для визуальной аналитики."""
    base = item.model_dump()
    year = int(pd.to_datetime(base["date"]).year)

    rows = []
    periods = []
    for month in range(1, 13):
        row = dict(base)
        row["date"] = f"{year}-{month:02d}-15"
        rows.append(row)
        periods.append(f"{year}-{month:02d}")

    df_rows = pd.DataFrame(rows)
    X = build_api_features(df_rows, state_counts=_state.state_counts)
    preds = _state.model.predict(X)

    points = [
        TimelinePointOut(period=per, prediction=round(max(0.0, float(val)), 2))
        for per, val in zip(periods, preds)
    ]
    return TimelinePredictOut(
        year=year,
        model_version=_state.model_version,
        points=points,
    )
