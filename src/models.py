import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier, DummyRegressor
from sklearn.ensemble import (
    HistGradientBoostingClassifier,
    HistGradientBoostingRegressor,
)
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    mean_absolute_error,
    r2_score,
    root_mean_squared_error,
)
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

from src.config import CLEAN_DATA_PATH
from src.features import FEATURES_PATH, build_api_features

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"


def load_model_data(sample_size: int = 40_000, seed: int = 42):
    """
    Шаг 11: Загружает витрину, берёт выборку и делит на train/test (80/20).
    Порог популярности (медиана цели) считается строго на train (без утечки).
    """
    df = pd.read_parquet(FEATURES_PATH)
    if len(df) > sample_size:
        df = df.sample(n=sample_size, random_state=seed).reset_index(drop=True)

    drop_cols = ["review_id", "review_count"]
    X = df.drop(columns=drop_cols).copy()
    y_reg = df["review_count"].astype("float64")

    cat_cols = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c])]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Для классификации: флаг превышения медианы (стратификация после расчёта на train)
    X_train, X_test, y_reg_train, y_reg_test = train_test_split(
        X, y_reg, test_size=0.2, random_state=seed
    )
    med_train = float(y_reg_train.median())
    y_clf_train = (y_reg_train > med_train).astype(int)
    y_clf_test = (y_reg_test > med_train).astype(int)

    return (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
        num_cols,
        cat_cols,
        med_train,
    )


def make_preprocessor(num_cols: list[str], cat_cols: list[str]) -> ColumnTransformer:
    """Общий препроцессор внутри Pipeline: StandardScaler + OneHotEncoder."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), num_cols),
            (
                "cat",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                cat_cols,
            ),
        ]
    )


def train_and_evaluate_all(
    sample_size: int = 40_000, seed: int = 42, save_artifacts: bool = True
):
    """
    Шаги 11 и 13: Обучает Baseline, линейную модель и HistGradientBoosting для обеих задач,
    считает 5-fold CV и тест, перестановочную важность и сохраняет модели в models/.
    """
    (
        X_train,
        X_test,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
        num_cols,
        cat_cols,
        med_train,
    ) = load_model_data(sample_size=sample_size, seed=seed)

    # --- 1. РЕГРЕССИЯ (цель: review_count, основная метрика: MAE) ---
    reg_models = {
        "Baseline": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                ("model", DummyRegressor(strategy="median")),
            ]
        ),
        "Линейная": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                ("model", Ridge(alpha=10.0)),
            ]
        ),
        "Деревья": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                (
                    "model",
                    HistGradientBoostingRegressor(max_depth=8, random_state=seed),
                ),
            ]
        ),
    }

    rows_t10 = []
    fitted_reg = {}
    reg_extra = {}
    for name, pipe in reg_models.items():
        cv_scores = -cross_val_score(
            pipe,
            X_train,
            y_reg_train,
            cv=5,
            scoring="neg_mean_absolute_error",
            n_jobs=-1,
        )
        pipe.fit(X_train, y_reg_train)
        pred = pipe.predict(X_test)

        test_mae = float(mean_absolute_error(y_reg_test, pred))
        test_rmse = float(root_mean_squared_error(y_reg_test, pred))
        test_r2 = float(r2_score(y_reg_test, pred))

        rows_t10.append(
            {
                "Задача": "Регрессия (MAE)",
                "Модель": name,
                "Кросс-валидация, среднее ± разброс": f"{cv_scores.mean():.2f} ± {cv_scores.std():.2f}",
                "Тест": round(test_mae, 2),
            }
        )
        fitted_reg[name] = pipe
        reg_extra[name] = {
            "MAE": round(test_mae, 2),
            "RMSE": round(test_rmse, 2),
            "R2": round(test_r2, 4),
        }

    # --- 2. КЛАССИФИКАЦИЯ (цель: review_count > медиана, основная метрика: F1 macro) ---
    clf_models = {
        "Baseline": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                ("model", DummyClassifier(strategy="most_frequent")),
            ]
        ),
        "Линейная": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                ("model", LogisticRegression(max_iter=500)),
            ]
        ),
        "Деревья": Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                (
                    "model",
                    HistGradientBoostingClassifier(max_depth=8, random_state=seed),
                ),
            ]
        ),
    }

    fitted_clf = {}
    clf_extra = {}
    best_cm = None
    for name, pipe in clf_models.items():
        cv_scores = cross_val_score(
            pipe, X_train, y_clf_train, cv=5, scoring="f1_macro", n_jobs=-1
        )
        pipe.fit(X_train, y_clf_train)
        pred = pipe.predict(X_test)

        test_f1 = float(f1_score(y_clf_test, pred, average="macro"))
        test_acc = float(accuracy_score(y_clf_test, pred))

        rows_t10.append(
            {
                "Задача": "Классификация (F1 macro)",
                "Модель": name,
                "Кросс-валидация, среднее ± разброс": f"{cv_scores.mean():.4f} ± {cv_scores.std():.4f}",
                "Тест": round(test_f1, 4),
            }
        )
        fitted_clf[name] = pipe
        clf_extra[name] = {
            "F1_macro": round(test_f1, 4),
            "Accuracy": round(test_acc, 4),
        }
        if name == "Деревья":
            best_cm = confusion_matrix(y_clf_test, pred)

    table10 = pd.DataFrame(rows_t10)

    # --- 3. ПЕРЕСТАНОВОЧНАЯ ВАЖНОСТЬ (лучшие модели — Деревья) ---
    best_reg = fitted_reg["Деревья"]
    best_clf = fitted_clf["Деревья"]

    imp_reg = permutation_importance(
        best_reg,
        X_test,
        y_reg_test,
        scoring="neg_mean_absolute_error",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    top_reg = sorted(
        zip(X_test.columns, imp_reg.importances_mean), key=lambda p: p[1], reverse=True
    )[:10]

    imp_clf = permutation_importance(
        best_clf,
        X_test,
        y_clf_test,
        scoring="f1_macro",
        n_repeats=5,
        random_state=seed,
        n_jobs=-1,
    )
    top_clf = sorted(
        zip(X_test.columns, imp_clf.importances_mean), key=lambda p: p[1], reverse=True
    )[:10]

    if save_artifacts:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(best_reg, MODELS_DIR / "regressor.joblib")
        joblib.dump(best_clf, MODELS_DIR / "classifier.joblib")

        imp_rows = [
            {"feature": n, "importance": round(float(v), 5)} for n, v in top_reg
        ]
        with open(MODELS_DIR / "importance.json", "w", encoding="utf-8") as fh:
            json.dump(imp_rows, fh, ensure_ascii=False, indent=2)

    return {
        "table10": table10,
        "reg_extra": reg_extra,
        "clf_extra": clf_extra,
        "best_cm": best_cm,
        "top_reg": top_reg,
        "top_clf": top_clf,
        "med_train": med_train,
        "X_train": X_train,
        "X_test": X_test,
        "y_clf_train": y_clf_train,
        "y_clf_test": y_clf_test,
        "num_cols": num_cols,
        "cat_cols": cat_cols,
    }


def overfitting_experiment(
    X_train, X_test, y_train, y_test, num_cols, cat_cols, seed: int = 42
) -> pd.DataFrame:
    """
    Шаг 12: Обучает дерево решений с глубиной 1, 2, 4, 8, 16 и без ограничения (Таблица 11).
    """
    depths = [1, 2, 4, 8, 16, None]
    rows = []
    for d in depths:
        pipe = Pipeline(
            [
                ("prep", make_preprocessor(num_cols, cat_cols)),
                ("tree", DecisionTreeClassifier(max_depth=d, random_state=seed)),
            ]
        )
        pipe.fit(X_train, y_train)
        tr_f1 = float(f1_score(y_train, pipe.predict(X_train), average="macro"))
        te_f1 = float(f1_score(y_test, pipe.predict(X_test), average="macro"))
        rows.append(
            {
                "Глубина дерева": "без ограничения" if d is None else str(d),
                "Обучающая часть (F1 macro)": round(tr_f1, 4),
                "Тестовая часть (F1 macro)": round(te_f1, 4),
            }
        )
    return pd.DataFrame(rows)


def train_api_regressor(
    sample_size: int = 40_000, seed: int = 42, save: bool = True
) -> dict:
    """
    ЛР № 4 (Шаг 3): Обучает облегчённую регрессионную модель на 7 исходных полях,
    которые пользователь вводит в окне Tkinter.
    Сохраняет модель в models/api_regressor.joblib и возвращает её метрики.
    """
    df_clean = pd.read_parquet(CLEAN_DATA_PATH)
    df_mart = pd.read_parquet(FEATURES_PATH)

    # Берём реальное число записей по штатам из полной витрины (как это сделает сервис)
    state_counts = (
        df_mart.groupby("state", observed=True)["state_records_count"]
        .first()
        .astype(int)
        .to_dict()
    )

    if len(df_clean) > sample_size:
        df_clean = df_clean.sample(n=sample_size, random_state=seed).reset_index(
            drop=True
        )

    # Строим признаки той же функцией build_api_features, что и в сервисе
    X = build_api_features(df_clean, state_counts=state_counts)
    y = df_clean["review_count"].astype("float64")

    cat_cols = ["state"]
    num_cols = [c for c in X.columns if c != "state"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=seed
    )

    pipe = Pipeline(
        [
            ("prep", make_preprocessor(num_cols, cat_cols)),
            ("model", HistGradientBoostingRegressor(max_depth=8, random_state=seed)),
        ]
    )
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    metrics = {
        "MAE": round(float(mean_absolute_error(y_test, pred)), 2),
        "RMSE": round(float(root_mean_squared_error(y_test, pred)), 2),
        "R2": round(float(r2_score(y_test, pred)), 4),
    }

    if save:
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        joblib.dump(pipe, MODELS_DIR / "api_regressor.joblib")

    return metrics


if __name__ == "__main__":
    print("Запуск обучения и сохранения моделей (python -m src.models)...")
    res = train_and_evaluate_all(sample_size=40_000, seed=42, save_artifacts=True)
    print("\nТаблица 10 — Сравнение моделей:")
    print(res["table10"].to_string(index=False))
    print(
        f"\nМодели сохранены в {MODELS_DIR}: regressor.joblib, classifier.joblib, importance.json"
    )
