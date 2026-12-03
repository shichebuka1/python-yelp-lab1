import time

import numpy as np
import pandas as pd


def target_summary(series: pd.Series) -> pd.DataFrame:
    """
    Шаг 3 (Таблица 1): Считает основные описательные статистики целевой переменной
    и определяет направление скошенности распределения.
    """
    # Убираем пропуски для расчёта числовых статистик
    clean = series.dropna()

    median_val = float(clean.median())
    mean_val = float(clean.mean())

    # Определяем скошенность: если среднее больше медианы — хвост тянется вправо
    if mean_val > median_val:
        skew_direction = "Вправо (правосторонняя)"
    elif mean_val < median_val:
        skew_direction = "Влево (левосторонняя)"
    else:
        skew_direction = "Симметричное"

    rows = [
        ("Число наблюдений", len(series)),
        ("Число пропусков", int(series.isna().sum())),
        ("Минимум", round(float(clean.min()), 2)),
        ("Первый квартиль (Q1)", round(float(clean.quantile(0.25)), 2)),
        ("Медиана", round(median_val, 2)),
        ("Среднее", round(mean_val, 2)),
        ("Третий квартиль (Q3)", round(float(clean.quantile(0.75)), 2)),
        ("Максимум", round(float(clean.max()), 2)),
        ("Скошенность", skew_direction),
    ]
    return pd.DataFrame(rows, columns=["Показатель", "Значение"])


def build_time_series(df: pd.DataFrame, date_col: str, target_col: str) -> pd.DataFrame:
    """
    Шаг 4 (Таблица 2): Собирает помесячный ряд (число записей, медиана и среднее цели).
    Пустые месяцы сохраняются в ряду с нулевым числом записей.
    """
    # Приводим каждую дату к первому числу её месяца (например, 2018-05-01)
    temp = df[[date_col, target_col]].copy()
    temp["period"] = temp[date_col].dt.to_period("M").dt.to_timestamp()

    # Считаем агрегаты по тем месяцам, где есть данные
    grouped = temp.groupby("period")[target_col].agg(
        count="size",
        median="median",
        mean="mean",
    )

    # Строим полный календарь месяцев от минимальной даты до максимальной
    full_calendar = pd.date_range(
        start=temp["period"].min(),
        end=temp["period"].max(),
        freq="MS",
    )

    # Накладываем данные на полный календарь, чтобы не потерять пустые месяцы
    ts = grouped.reindex(full_calendar)
    ts.index.name = "Период"

    # В пустых периодах ставим 0 записей, а медиану и среднее оставляем пустыми (NaN)
    ts["count"] = ts["count"].fillna(0).astype(int)
    ts["median"] = ts["median"].round(2)
    ts["mean"] = ts["mean"].round(2)

    ts = ts.reset_index()
    ts.columns = ["Период", "Число записей", "Медиана цели", "Среднее цели"]
    return ts


def group_aggregates(df: pd.DataFrame, group_col: str, target_col: str) -> pd.DataFrame:
    """
    Шаг 5 (Таблица 3): Считает число записей, медиану, среднее и долю пропусков
    по каждой группе (редкие категории остаются отдельными строками).
    """
    agg = (
        df.groupby(group_col, observed=True)[target_col]
        .agg(
            Число="size",
            Медиана="median",
            Среднее="mean",
            Доля_пропусков=lambda s: s.isna().mean(),
        )
        .reset_index()
    )

    # Сортируем группы от самых крупных к самым редким
    agg = agg.sort_values(by="Число", ascending=False).reset_index(drop=True)
    agg["Медиана"] = agg["Медиана"].round(2)
    agg["Среднее"] = agg["Среднее"].round(2)
    agg["Доля пропусков"] = agg["Доля_пропусков"].round(4)
    agg = agg.drop(columns=["Доля_пропусков"])
    agg = agg.rename(columns={group_col: "Группа"})
    return agg


def merge_rare_categories(
    series: pd.Series, threshold: float = 0.01, other_label: str = "Прочие"
) -> tuple[pd.Series, int]:
    """
    Шаг 5: Объединяет категории с долей меньше threshold (по умолчанию 1%)
    в группу 'Прочие' для графиков. Возвращает новый столбец и число слитых категорий.
    """
    # Считаем долю каждой категории от общего числа записей
    shares = series.value_counts(normalize=True)
    rare_cats = shares[shares < threshold].index.tolist()

    # Переводим в строки, чтобы безопасно заменить редкие значения на 'Прочие'
    merged = series.astype(str).replace(rare_cats, other_label)
    return merged, len(rare_cats)


def build_pivot_table(
    df: pd.DataFrame, group_col: str, date_col: str, target_col: str
) -> pd.DataFrame:
    """
    Шаг 5: Строит сводную таблицу (строки — группы, столбцы — годы,
    в ячейках — медиана цели). Пустые ячейки остаются пустыми (NaN).
    """
    temp = df[[group_col, date_col, target_col]].copy()
    temp["year"] = temp[date_col].dt.year

    # Оставляем порядок групп по убыванию общего числа записей
    group_order = temp[group_col].value_counts().index.tolist()

    pivot = pd.pivot_table(
        temp,
        index=group_col,
        columns="year",
        values=target_col,
        aggfunc="median",
        observed=True,
    )
    return pivot.reindex(group_order)


def detect_anomalies_iqr(series: pd.Series) -> tuple[pd.Series, int]:
    """
    Шаг 6 (Правило 1): Поиск выбросов по межквартильному размаху (IQR).
    Границы: Q1 - 1.5 * IQR и Q3 + 1.5 * IQR.
    Возвращает булеву маску и число отмеченных строк.
    """
    q1 = series.quantile(0.25)
    q3 = series.quantile(0.75)
    iqr = q3 - q1

    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr

    mask = (series < lower) | (series > upper)
    mask = mask.fillna(False)
    return mask, int(mask.sum())


def detect_anomalies_zscore(
    series: pd.Series, threshold: float = 3.0
) -> tuple[pd.Series, int]:
    """
    Шаг 6 (Правило 2): Поиск выбросов по z-оценке (|z| > 3).
    Возвращает булеву маску и число отмеченных строк.
    """
    mean_val = series.mean()
    std_val = series.std()

    z_scores = (series - mean_val) / std_val
    mask = z_scores.abs() > threshold
    mask = mask.fillna(False)
    return mask, int(mask.sum())


def compare_anomaly_rules(
    series: pd.Series,
) -> tuple[pd.DataFrame, pd.Series, pd.Series, pd.Series]:
    """
    Шаг 6 (Таблица 4): Сопоставляет два правила поиска аномалий (IQR и |z| > 3),
    возвращает сводную таблицу и три маски (IQR, z-score, пересечение).
    """
    n_total = len(series)
    mask_iqr, count_iqr = detect_anomalies_iqr(series)
    mask_z, count_z = detect_anomalies_zscore(series, threshold=3.0)

    # Пересечение: строки, которые отметили ОБА правила одновременно
    mask_both = mask_iqr & mask_z
    count_both = int(mask_both.sum())

    table4 = pd.DataFrame(
        [
            {
                "Правило": "Межквартильный размах (IQR, 1.5×IQR)",
                "Число отмеченных": count_iqr,
                "Доля": round(count_iqr / n_total, 4),
                "Совпало со вторым": count_both,
            },
            {
                "Правило": "Модуль z-оценки > 3 (|z| > 3)",
                "Число отмеченных": count_z,
                "Доля": round(count_z / n_total, 4),
                "Совпало со вторым": count_both,
            },
            {
                "Правило": "Пересечение",
                "Число отмеченных": count_both,
                "Доля": round(count_both / n_total, 4),
                "Совпало со вторым": "—",
            },
        ]
    )
    return table4, mask_iqr, mask_z, mask_both


def mean_loop(values) -> float:
    """
    Шаг 7: Вычисление среднего значения обычным циклом Python (из подраздела 2.7).
    """
    total = 0.0
    count = 0
    for value in values:
        # Проверка на пропуск NaN: пропуск не равен сам себе
        if value == value:  # noqa: PLR0124
            total += float(value)
            count += 1
    return total / count


def mean_numpy(values) -> float:
    """
    Шаг 7: Вычисление среднего значения средствами numpy (из подраздела 2.7).
    """
    array = np.asarray(values, dtype="float64")
    return float(np.nanmean(array))


def median_seconds(func, values) -> float:
    """
    Шаг 7: Первый прогон разогревает кэш и не учитывается,
    затем 3 замера и возвращается медиана времени в секундах.
    """
    func(values)  # Разогрев кэша
    marks = []
    for _ in range(3):
        started = time.perf_counter()
        func(values)
        marks.append(time.perf_counter() - started)
    marks.sort()
    return marks[1]


def benchmark_loop_vs_numpy(values) -> pd.DataFrame:
    """
    Шаг 7 (Таблица 5): Сверяет результаты цикла и numpy, замеряет время
    и формирует таблицу сравнения.
    """
    res_loop = mean_loop(values)
    res_numpy = mean_numpy(values)

    # Проверяем, что оба способа выдали одинаковый результат
    if not np.isclose(res_loop, res_numpy, rtol=1e-9):
        raise ValueError(f"Результаты разошлись: loop={res_loop}, numpy={res_numpy}")

    t_loop = median_seconds(mean_loop, values)
    t_numpy = median_seconds(mean_numpy, values)
    ratio = t_loop / t_numpy

    table5 = pd.DataFrame(
        [
            ("Цикл Python", round(t_loop, 6), round(res_loop, 4)),
            ("numpy", round(t_numpy, 6), round(res_numpy, 4)),
            ("Отношение цикл / numpy", round(ratio, 2), "—"),
            ("Число значений", len(values), "—"),
        ],
        columns=["Способ", "Медиана времени, с", "Значение метрики"],
    )
    return table5
