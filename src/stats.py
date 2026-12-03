import numpy as np
import pandas as pd
from scipy.stats import kruskal, mannwhitneyu
from statsmodels.stats.multitest import multipletests
from statsmodels.stats.proportion import proportions_ztest


def bootstrap_median(values, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    """
    Шаг 2: Оценивает 95%-й доверительный интервал медианы методом бутстрапа.
    Для ускорения на 200 000 строк используем векторизацию пакетами.
    """
    rng = np.random.default_rng(seed)
    arr = np.asarray(values, dtype="float64")
    arr = arr[~np.isnan(arr)]
    n = len(arr)

    medians = np.empty(n_boot, dtype="float64")
    for i in range(n_boot):
        sample = rng.choice(arr, size=n, replace=True)
        medians[i] = np.median(sample)

    low, high = np.percentile(medians, [2.5, 97.5])
    return float(low), float(high)


def bootstrap_median_diff(
    values_a, values_b, n_boot: int = 1000, seed: int = 42
) -> tuple[float, float, float]:
    """
    Считает разность медиан (A - B) и её 95%-й бутстрап-интервал
    для оценки размера эффекта в гипотезе 1.
    """
    rng = np.random.default_rng(seed)
    a = np.asarray(values_a, dtype="float64")
    b = np.asarray(values_b, dtype="float64")
    a = a[~np.isnan(a)]
    b = b[~np.isnan(b)]

    diff_obs = float(np.median(a) - np.median(b))
    diffs = np.empty(n_boot, dtype="float64")
    for i in range(n_boot):
        sa = rng.choice(a, size=len(a), replace=True)
        sb = rng.choice(b, size=len(b), replace=True)
        diffs[i] = np.median(sa) - np.median(sb)

    low, high = np.percentile(diffs, [2.5, 97.5])
    return diff_obs, float(low), float(high)


def distribution_stats(series: pd.Series, n_boot: int = 2000) -> dict:
    """
    Шаг 2: Считает среднее, медиану, асимметрию до и после log1p
    и бутстрап-интервал медианы (Таблица 2).
    """
    clean = series.dropna().astype("float64")
    log_vals = np.log1p(clean)
    ci_low, ci_high = bootstrap_median(clean, n_boot=n_boot, seed=42)

    return {
        "Среднее": round(float(clean.mean()), 2),
        "Медиана": round(float(clean.median()), 2),
        "Асимметрия в исходной шкале": round(float(clean.skew()), 3),
        "Асимметрия после log1p": round(float(log_vals.skew()), 3),
        "95%-й бутстрап-интервал медианы": f"[{ci_low:.2f}; {ci_high:.2f}]",
        "Число повторов бутстрапа": n_boot,
    }


def test_two_groups_mw(
    df: pd.DataFrame, group_col: str, target_col: str, g1: str, g2: str
) -> dict:
    """
    Гипотеза 1: Тест Манна-Уитни для двух групп + разность медиан с бутстрап-интервалом.
    """
    a = df.loc[df[group_col] == g1, target_col].dropna()
    b = df.loc[df[group_col] == g2, target_col].dropna()

    stat, p_val = mannwhitneyu(a, b, alternative="two-sided")
    diff, low, high = bootstrap_median_diff(a, b, n_boot=1000, seed=42)
    pct_diff = (diff / np.median(b)) * 100

    return {
        "stat": float(stat),
        "p_value": float(p_val),
        "median_g1": float(np.median(a)),
        "median_g2": float(np.median(b)),
        "diff": diff,
        "ci_low": low,
        "ci_high": high,
        "pct_diff": float(pct_diff),
    }


def test_multi_groups_kruskal(
    df: pd.DataFrame, group_col: str, target_col: str, groups_list: list[str]
) -> tuple[float, float, pd.DataFrame]:
    """
    Гипотеза 2: Тест Краскела-Уоллиса + попарные тесты Манна-Уитни с поправкой Холма.
    """
    groups = {g: df.loc[df[group_col] == g, target_col].dropna() for g in groups_list}
    kw_stat, kw_p = kruskal(*groups.values())

    names = list(groups.keys())
    pairs = [(a, b) for i, a in enumerate(names) for b in names[i + 1 :]]
    raw_p = [mannwhitneyu(groups[a], groups[b]).pvalue for a, b in pairs]
    reject, adj_p, _, _ = multipletests(raw_p, method="holm")

    pairs_df = pd.DataFrame(
        {
            "Группа A": [p[0] for p in pairs],
            "Группа B": [p[1] for p in pairs],
            "Медиана A": [float(groups[p[0]].median()) for p in pairs],
            "Медиана B": [float(groups[p[1]].median()) for p in pairs],
            "p_raw": raw_p,
            "p_holm": adj_p,
            "Значимо (alpha=0.05)": reject,
        }
    )
    return float(kw_stat), float(kw_p), pairs_df


def test_proportions_by_date(
    df: pd.DataFrame, date_col: str, flag_series: pd.Series, split_date: str
) -> dict:
    """
    Гипотеза 3: z-тест для двух долей до и после выбранной даты.
    """
    before_mask = df[date_col] < pd.Timestamp(split_date)
    after_mask = ~before_mask

    count = np.array([flag_series[before_mask].sum(), flag_series[after_mask].sum()])
    nobs = np.array([before_mask.sum(), after_mask.sum()])

    z_stat, p_val = proportions_ztest(count, nobs)
    p_before = float(count[0] / nobs[0])
    p_after = float(count[1] / nobs[1])
    diff_pp = (p_after - p_before) * 100

    return {
        "z_stat": float(z_stat),
        "p_value": float(p_val),
        "p_before": p_before,
        "p_after": p_after,
        "diff_pp": diff_pp,
        "n_before": int(nobs[0]),
        "n_after": int(nobs[1]),
    }


def correlation_diff(
    df: pd.DataFrame, numeric_cols: list[str]
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Шаг 4: Считает матрицы корреляций Пирсона, Спирмена и их разность (Пирсон - Спирмен).
    """
    pearson = df[numeric_cols].corr(method="pearson")
    spearman = df[numeric_cols].corr(method="spearman")
    diff = pearson - spearman
    return pearson, spearman, diff


def check_simpson(
    df: pd.DataFrame, flag_col: str, group_col: str, target_col: str, top_n: int = 8
) -> tuple[float, pd.Series]:
    """
    Шаг 4: Проверка на парадокс Симпсона — сравнение разности медиан (True - False)
    во всём наборе и внутри крупнейших групп.
    """
    overall = df.groupby(flag_col, observed=True)[target_col].median()
    overall_diff = float(overall[True] - overall[False])

    top_groups = df[group_col].value_counts().head(top_n).index
    sub = df[df[group_col].isin(top_groups)]
    inside = (
        sub.groupby([group_col, flag_col], observed=True)[target_col].median().unstack()
    )
    inside_diff = (inside[True] - inside[False]).dropna().sort_values()

    return overall_diff, inside_diff
