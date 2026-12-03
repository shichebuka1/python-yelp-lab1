import numpy as np
import pandas as pd
from statsmodels.tsa.seasonal import seasonal_decompose


def build_monthly_series(df: pd.DataFrame, date_col: str = "date") -> pd.Series:
    """
    Шаг 5: Собирает месячный временной ряд числа записей (с сохранением пустых месяцев).
    """
    s = df.set_index(date_col).resample("ME").size()
    return s.rename("records")


def smooth_series(
    series: pd.Series, window: int = 6, alpha: float = 0.3
) -> pd.DataFrame:
    """
    Шаг 5: Скользящее среднее, скользящая медиана и экспоненциальное сглаживание.
    """
    return pd.DataFrame(
        {
            "series": series,
            "rolling_mean": series.rolling(window, center=True).mean(),
            "rolling_median": series.rolling(window, center=True).median(),
            "ewm": series.ewm(alpha=alpha).mean(),
        }
    )


def decompose_and_anomalies(series: pd.Series, period: int = 12) -> tuple:
    """
    Шаг 5: Аддитивная декомпозиция и поиск выбросов по остатку (3 * 1.4826 * MAD).
    """
    parts = seasonal_decompose(series, model="additive", period=period)
    resid = parts.resid.dropna()
    med = resid.median()
    spread = 1.4826 * (resid - med).abs().median()
    outliers = resid[(resid - med).abs() > 3 * spread]
    return parts, outliers


def find_changepoints(series: pd.Series, window: int = 12, top_n: int = 3) -> pd.Series:
    """
    Шаг 5: Поиск кандидатов в точки перелома — сравнение среднего за w периодов до и после.
    """
    diffs = {}
    for i in range(window, len(series) - window):
        before = series.iloc[i - window : i].mean()
        after = series.iloc[i : i + window].mean()
        diffs[series.index[i]] = abs(after - before)
    return pd.Series(diffs).sort_values(ascending=False).head(top_n)


def build_group_indices(
    df: pd.DataFrame,
    date_col: str,
    group_col: str,
    groups: list[str],
    base_periods: int = 4,
) -> pd.DataFrame:
    """
    Шаг 6: Приводит месячные ряды выбранных групп к индексу (среднее первых 4 ненулевых периодов = 100).
    """
    # Берём период с 2010 по 2018 год, где у всех крупных штатов уже есть стабильный поток записей
    sub = df[(df[date_col] >= "2010-01-01") & (df[date_col] < "2019-01-01")]
    result = {}
    for g in groups:
        s = sub[sub[group_col] == g].set_index(date_col).resample("ME").size()
        base = s.iloc[:base_periods].mean()
        result[g] = (s / base) * 100 if base > 0 else s
    return pd.DataFrame(result)


def naive_forecasts(
    series: pd.Series, h: int = 6, season: int = 12, k: int = 4
) -> tuple[pd.Series, dict]:
    """
    Шаг 6: Три наивных прогноза на отложенном хвосте длиной h периодов.
    """
    train, tail = series.iloc[:-h], series.iloc[-h:]
    last = np.repeat(train.iloc[-1], h)
    seasonal = train.iloc[-season:].to_numpy()[:h]
    mean_k = np.repeat(train.iloc[-k:].mean(), h)
    return tail, {
        "Последнее значение": last,
        "Сезонный наивный прогноз": seasonal,
        f"Среднее за {k} периодов": mean_k,
    }


def calc_metrics(fact: pd.Series, pred: np.ndarray) -> tuple[float, float]:
    """
    Считает MAE и MAPE (%). Если в хвосте есть нули, MAPE возвращает NaN.
    """
    y_true = np.asarray(fact, dtype="float64")
    y_pred = np.asarray(pred, dtype="float64")
    mae_val = float(np.mean(np.abs(y_true - y_pred)))
    if np.any(y_true == 0):
        mape_val = float("nan")
    else:
        mape_val = float(np.mean(np.abs((y_true - y_pred) / y_true)) * 100)
    return mae_val, mape_val
