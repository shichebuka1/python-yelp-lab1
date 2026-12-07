import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent


def get_features_path() -> Path:
    return Path(
        os.getenv(
            "FEATURES_PATH", PROJECT_ROOT / "data" / "processed" / "features.parquet"
        )
    )


def get_model_path() -> Path:
    return Path(
        os.getenv("MODEL_PATH", PROJECT_ROOT / "models" / "api_regressor.joblib")
    )


def get_importance_path() -> Path:
    return Path(
        os.getenv("IMPORTANCE_PATH", PROJECT_ROOT / "models" / "importance.json")
    )


def get_model_version() -> str:
    return os.getenv("MODEL_VERSION", "hgb-api-v1.0")
