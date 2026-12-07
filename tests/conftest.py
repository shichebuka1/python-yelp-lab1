import json

import joblib
import pandas as pd
import pytest
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import Ridge
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.features import build_api_features


@pytest.fixture()
def api_env(tmp_path, monkeypatch):
    """Создаёт маленькую витрину (60 строк), мини-модель и importance.json во временной папке."""
    states = ["LA", "PA", "FL"] * 20
    raw = pd.DataFrame(
        {
            "state": states,
            "business_stars": [4.5, 3.5, 4.0] * 20,
            "stars": [5, 3, 4] * 20,
            "useful": [i % 10 for i in range(60)],
            "is_open": [1, 1, 0] * 20,
            "date": pd.date_range("2018-01-01", periods=60, freq="D").strftime(
                "%Y-%m-%d"
            ),
            "text": [
                "Great food and amazing service, highly recommend!"
                if i % 2 == 0
                else "Nice place with friendly staff and good atmosphere."
                for i in range(60)
            ],
            "review_count": [
                400 + (i % 5) * 10 if s == "LA" else 150 + (i % 5) * 5
                for i, s in enumerate(states)
            ],
        }
    )

    # 1. Мини-витрина features.parquet (с нужными колонками для /groups/{name}/stats и агрегатов)
    mart = pd.DataFrame(
        {
            "review_id": [f"r_{i}" for i in range(60)],
            "review_count": raw["review_count"].astype("int32"),
            "state": raw["state"].astype("category"),
            "state_records_count": [20] * 60,
        }
    )
    features_path = tmp_path / "features.parquet"
    mart.to_parquet(features_path, index=False)

    # 2. Мини-модель, обученная на тех же признаках build_api_features
    X = build_api_features(raw, state_counts={"LA": 20, "PA": 20, "FL": 20})
    y = raw["review_count"].astype("float64")
    cat_cols = ["state"]
    num_cols = [c for c in X.columns if c != "state"]

    pipe = Pipeline(
        [
            (
                "prep",
                ColumnTransformer(
                    [
                        ("num", StandardScaler(), num_cols),
                        (
                            "cat",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            cat_cols,
                        ),
                    ]
                ),
            ),
            ("model", Ridge(alpha=1.0)),
        ]
    )
    pipe.fit(X, y)
    model_path = tmp_path / "api_regressor.joblib"
    joblib.dump(pipe, model_path)

    # 3. Мини-файл важности признаков importance.json (10 записей)
    importance = [
        {"feature": f"feat_{i}", "importance": round(10.0 - i * 0.5, 2)}
        for i in range(10)
    ]
    imp_path = tmp_path / "importance.json"
    imp_path.write_text(
        json.dumps(importance, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # Подменяем пути через переменные окружения
    monkeypatch.setenv("FEATURES_PATH", str(features_path))
    monkeypatch.setenv("MODEL_PATH", str(model_path))
    monkeypatch.setenv("IMPORTANCE_PATH", str(imp_path))
    monkeypatch.setenv("MODEL_VERSION", "test-v1.0")

    return {
        "features_path": features_path,
        "model_path": model_path,
        "importance_path": imp_path,
    }
