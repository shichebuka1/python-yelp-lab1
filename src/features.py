from collections import Counter
from pathlib import Path
import re

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from src.config import CLEAN_DATA_PATH, PROCESSED_DIR

PROJECT_ROOT = Path(__file__).resolve().parent.parent
FEATURES_PATH = PROCESSED_DIR / "features.parquet"
FEATURES_MD_PATH = PROJECT_ROOT / "FEATURES.md"

# Шаг 7: Регулярные выражения для сущностей предметной области Yelp
TOKEN_RE = re.compile(r"[a-z]+")
MONEY_RE = re.compile(r"\$\d+(?:\.\d{1,2})?|\b\d+\s?(?:dollars?|bucks?)\b", re.I)
TIME_RE = re.compile(r"\b\d+\s?(?:min|mins|minutes?|hr|hrs|hours?)\b", re.I)
RATING_RE = re.compile(r"\b\d+\s?(?:stars?|/5|out of 5)\b", re.I)

# Базовый список английских стоп-слов
STOP_WORDS = {
    "the",
    "and",
    "was",
    "for",
    "that",
    "with",
    "this",
    "they",
    "have",
    "but",
    "not",
    "you",
    "are",
    "were",
    "had",
    "our",
    "all",
    "very",
    "there",
    "out",
    "just",
    "from",
    "here",
    "one",
    "get",
    "would",
    "about",
    "what",
    "when",
    "their",
    "which",
    "will",
    "can",
    "some",
    "more",
    "than",
    "been",
    "only",
    "also",
    "into",
    "could",
    "them",
    "she",
    "him",
    "her",
    "his",
    "its",
    "did",
    "has",
    "too",
    "back",
    "even",
    "much",
    "well",
    "really",
    "like",
    "got",
}


def tokenize(text: str) -> list[str]:
    """Очистка текста, приведение к нижнему регистру, удаление стоп-слов и коротких токенов."""
    if not isinstance(text, str):
        return []
    words = TOKEN_RE.findall(text.lower())
    return [w for w in words if w not in STOP_WORDS and len(w) > 2]


def text_frequencies(
    texts: pd.Series, top_n: int = 30
) -> tuple[list[tuple], list[tuple]]:
    """Шаг 7: Строит частотный словарь слов и биграмм."""
    freq, pairs = Counter(), Counter()
    for text in texts:
        words = tokenize(text)
        freq.update(words)
        pairs.update(zip(words, words[1:]))
    return freq.most_common(top_n), pairs.most_common(top_n)


def word_shares_by_year(
    df: pd.DataFrame, words: list[str], date_col: str = "date"
) -> pd.DataFrame:
    """Шаг 7: Доля записей по годам, в которых встречается каждое из выбранных слов."""
    years = df[date_col].dt.year
    lower_text = df["text"].fillna("").str.lower()
    result = {}
    for w in words:
        pattern = rf"\b{re.escape(w)}\b"
        has_w = lower_text.str.contains(pattern, regex=True)
        result[w] = has_w.groupby(years).mean() * 100
    # Берём полные годы 2006–2018 (в 2005 и 2019 слишком мало записей)
    res_df = pd.DataFrame(result)
    return res_df.loc[(res_df.index >= 2006) & (res_df.index <= 2018)]


def tfidf_characteristic_words(
    df: pd.DataFrame,
    group_col: str,
    groups: list[str],
    top_n: int = 5,
    max_rows: int = 60_000,
) -> dict[str, list[tuple[str, float]]]:
    """
    Шаг 7: Через TF-IDF находит по top_n характерных слов для каждой группы
    (разность среднего TF-IDF веса в группе и среднего по набору).
    """
    sub = df[df[group_col].isin(groups)].copy()
    if len(sub) > max_rows:
        sub = sub.sample(n=max_rows, random_state=42)

    vec = TfidfVectorizer(
        max_features=3000,
        stop_words="english",
        token_pattern=r"\b[a-z]{3,}\b",
    )
    X = vec.fit_transform(sub["text"].fillna(""))
    terms = np.array(vec.get_feature_names_out())
    overall_mean = np.asarray(X.mean(axis=0)).ravel()

    top_by_group = {}
    group_vals = sub[group_col].to_numpy()
    for g in groups:
        mask = group_vals == g
        group_mean = np.asarray(X[mask].mean(axis=0)).ravel()
        diff = group_mean - overall_mean
        top_idx = np.argsort(diff)[::-1][:top_n]
        top_by_group[g] = [(str(terms[i]), round(float(diff[i]), 4)) for i in top_idx]
    return top_by_group


def build_feature_mart(
    df: pd.DataFrame,
    save: bool = True,
) -> tuple[pd.DataFrame, pd.DataFrame, list[dict]]:
    """
    Шаг 8: Собирает витрину признаков из 4 источников + исходных числовых,
    выполняет отбор (постоянные >95% и корреляция |r| > 0.9),
    сохраняет features.parquet и генерирует FEATURES.md.
    ВАЖНО: целевая переменная review_count не участвует в расчёте признаков (без утечки).
    """
    feat = pd.DataFrame(index=df.index)
    meta: list[dict] = []

    def add_col(name: str, values, source: str, desc: str, for_model: str = "да"):
        feat[name] = values
        meta.append(
            {
                "name": name,
                "dtype": str(feat[name].dtype),
                "source": source,
                "desc": desc,
                "for_model": for_model,
            }
        )

    # Ключ и цель (в модель как признаки не подаются)
    add_col(
        "review_id",
        df["review_id"].astype("string"),
        "ключ",
        "уникальный ID отзыва",
        "нет",
    )
    add_col(
        "review_count",
        df["review_count"].astype("int32"),
        "цель",
        "число отзывов у заведения (цель)",
        "нет",
    )

    # 1. Исходные числовые признаки
    add_col(
        "stars", df["stars"].astype("int8"), "Исходные числовые", "оценка отзыва (1–5)"
    )
    add_col(
        "useful",
        df["useful"].astype("int32"),
        "Исходные числовые",
        "число голосов useful",
    )
    add_col(
        "funny", df["funny"].astype("int32"), "Исходные числовые", "число голосов funny"
    )
    add_col(
        "cool", df["cool"].astype("int32"), "Исходные числовые", "число голосов cool"
    )
    add_col(
        "business_stars",
        df["business_stars"].astype("float32"),
        "Исходные числовые",
        "средний рейтинг заведения",
    )
    add_col(
        "latitude",
        df["latitude"].astype("float32"),
        "Исходные числовые",
        "широта заведения",
    )
    add_col(
        "longitude",
        df["longitude"].astype("float32"),
        "Исходные числовые",
        "долгота заведения",
    )
    add_col(
        "is_open",
        df["is_open"].astype("int8"),
        "Исходные числовые",
        "флаг открытого заведения (0/1)",
    )

    # 2. Признаки из даты
    dt = df["date"]
    add_col("year", dt.dt.year.astype("int16"), "Дата", "год публикации отзыва")
    add_col("month", dt.dt.month.astype("int8"), "Дата", "месяц публикации (1–12)")
    add_col("quarter", dt.dt.quarter.astype("int8"), "Дата", "квартал публикации (1–4)")
    add_col(
        "dayofweek", dt.dt.dayofweek.astype("int8"), "Дата", "день недели (0=Пн, 6=Вс)"
    )
    add_col(
        "is_weekend",
        (dt.dt.dayofweek >= 5).astype("int8"),
        "Дата",
        "флаг выходного дня (Сб/Вс)",
    )
    add_col(
        "days_since_start",
        (dt - dt.min()).dt.days.astype("int32"),
        "Дата",
        "число дней от начала наблюдений",
    )

    # 3. Категории (частотное кодирование для многозначных, state остаётся категорией для OHE)
    add_col(
        "state",
        df["state"].astype("category"),
        "Категории",
        "штат заведения (для OHE в Pipeline)",
    )
    city_freq = (
        df["city"].map(df["city"].value_counts(normalize=True)).astype("float32")
    )
    add_col(
        "city_freq",
        city_freq,
        "Категории",
        "доля записей города (частотное кодирование)",
    )

    if "main_category" in df.columns:
        cat_freq = (
            df["main_category"]
            .map(df["main_category"].value_counts(normalize=True))
            .astype("float32")
        )
        add_col(
            "main_category_freq",
            cat_freq,
            "Категории",
            "доля записей главной категории",
        )
    if "user_id" in df.columns:
        user_freq = (
            df["user_id"]
            .map(df["user_id"].value_counts(normalize=True))
            .astype("float32")
        )
        add_col("user_freq", user_freq, "Категории", "доля записей автора отзыва")

    # 4. Агрегаты по группе (БЕЗ использования целевой review_count!)
    state_cnt = (
        df.groupby("state", observed=True)["stars"].transform("size").astype("int32")
    )
    add_col(
        "state_records_count", state_cnt, "Агрегаты по группе", "число записей в штате"
    )

    city_b_stars_med = (
        df.groupby("city", observed=True)["business_stars"]
        .transform("median")
        .astype("float32")
    )
    add_col(
        "city_b_stars_median",
        city_b_stars_med,
        "Агрегаты по группе",
        "медиана business_stars в городе",
    )
    add_col(
        "b_stars_diff_city",
        (df["business_stars"].astype("float32") - city_b_stars_med).astype("float32"),
        "Агрегаты по группе",
        "отклонение business_stars от медианы города",
    )

    city_useful_mean = (
        df.groupby("city", observed=True)["useful"].transform("mean").astype("float32")
    )
    add_col(
        "city_useful_mean",
        city_useful_mean,
        "Агрегаты по группе",
        "среднее useful в городе",
    )
    add_col(
        "useful_diff_city",
        (df["useful"].astype("float32") - city_useful_mean).astype("float32"),
        "Агрегаты по группе",
        "отклонение useful от среднего по городу",
    )

    # 5. Текстовые признаки (длина, слова, сущности по regex, флаги характерных слов)
    txt = df["text"].fillna("")
    txt_lower = txt.str.lower()

    text_len = txt.str.len().astype("int32")
    word_count = txt.str.split().str.len().astype("int32")
    add_col("text_len", text_len, "Текст", "длина текста отзыва в символах")
    add_col("word_count", word_count, "Текст", "число слов в отзыве")
    add_col(
        "avg_word_len",
        (text_len / (word_count + 1)).astype("float32"),
        "Текст",
        "средняя длина слова (символов)",
    )
    add_col(
        "excl_count",
        txt.str.count("!").astype("int16"),
        "Текст",
        "число восклицательных знаков",
    )
    add_col(
        "upper_ratio",
        (txt.str.count(r"[A-Z]") / (text_len + 1)).astype("float32"),
        "Текст",
        "доля заглавных букв в тексте",
    )

    money_cnt = txt.str.count(MONEY_RE).astype("int16")
    time_cnt = txt.str.count(TIME_RE).astype("int16")
    rating_cnt = txt.str.count(RATING_RE).astype("int16")

    add_col("money_count", money_cnt, "Текст", "число упоминаний сумм ($/dollars)")
    add_col(
        "has_money",
        (money_cnt > 0).astype("int8"),
        "Текст",
        "флаг наличия суммы в тексте",
    )
    add_col("time_count", time_cnt, "Текст", "число упоминаний времени (min/hours)")
    add_col(
        "has_time",
        (time_cnt > 0).astype("int8"),
        "Текст",
        "флаг упоминания времени ожидания",
    )
    add_col(
        "has_rating_mention",
        (rating_cnt > 0).astype("int8"),
        "Текст",
        "флаг упоминания оценки (stars/5)",
    )

    for kw in ["food", "service", "great", "wait", "recommend"]:
        flag = txt_lower.str.contains(rf"\b{kw}\b", regex=True).astype("int8")
        add_col(f"has_{kw}", flag, "Текст", f"флаг наличия слова '{kw}'")

    # --- ОТБОР ПРИЗНАКОВ ---
    dropped: list[dict] = []
    protected = {"review_id", "review_count"}
    feature_cols = [c for c in feat.columns if c not in protected]

    # Правило 1: почти постоянные столбцы (одно значение > 95% строк)
    for col in list(feature_cols):
        top_share = feat[col].value_counts(normalize=True, dropna=False).iloc[0]
        if top_share > 0.95:
            dropped.append(
                {
                    "name": col,
                    "source": next(m["source"] for m in meta if m["name"] == col),
                    "reason": f"почти постоянный (доминирующее значение: {top_share * 100:.1f}% > 95%)",
                }
            )
            feature_cols.remove(col)

    # Правило 2: сильная корреляция Пирсона (|r| > 0.9) среди числовых признаков
    num_candidates = [c for c in feature_cols if pd.api.types.is_numeric_dtype(feat[c])]
    corr_mat = feat[num_candidates].corr(method="pearson").abs()
    to_drop_corr: dict[str, str] = {}
    for i, c1 in enumerate(num_candidates):
        if c1 in to_drop_corr:
            continue
        for c2 in num_candidates[i + 1 :]:
            if c2 in to_drop_corr:
                continue
            r_val = corr_mat.loc[c1, c2]
            if r_val > 0.9:
                to_drop_corr[c2] = f"корреляция с {c1} (|r| = {r_val:.3f} > 0.9)"

    for col, reason in to_drop_corr.items():
        dropped.append(
            {
                "name": col,
                "source": next(m["source"] for m in meta if m["name"] == col),
                "reason": reason,
            }
        )
        feature_cols.remove(col)

    final_cols = ["review_id", "review_count"] + feature_cols
    feat_final = feat[final_cols].copy()

    # Формируем Таблицу 7 (состав витрины по источникам)
    sources_order = [
        "Категории",
        "Дата",
        "Агрегаты по группе",
        "Текст",
        "Исходные числовые",
    ]
    kept_meta = [m for m in meta if m["name"] in feature_cols]

    rows_t7 = []
    for src_name in sources_order:
        cols_s = [m["name"] for m in kept_meta if m["source"] == src_name]
        drop_s = [d["name"] for d in dropped if d["source"] == src_name]
        rows_t7.append(
            {
                "Источник": src_name,
                "Колонок": len(cols_s),
                "Примеры": ", ".join(cols_s[:3]),
                "Отброшено при отборе": ", ".join(drop_s) if drop_s else "0",
            }
        )
    rows_t7.append(
        {
            "Источник": "Итого",
            "Колонок": len(feature_cols),
            "Примеры": "без учёта review_id и review_count",
            "Отброшено при отборе": str(len(dropped)),
        }
    )
    table7 = pd.DataFrame(rows_t7)

    if save:
        PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
        feat_final.to_parquet(FEATURES_PATH, index=False)
        _write_features_md(meta, feature_cols, dropped)

    return feat_final, table7, dropped


def _write_features_md(
    meta: list[dict], kept_cols: list[str], dropped: list[dict]
) -> None:
    """Генерирует файл FEATURES.md в корне репозитория по формату методички."""
    lines = [
        "# Описание витрины признаков (`data/processed/features.parquet`)",
        "",
        f"Всего строк: 199 980. Признаков после отбора: **{len(kept_cols)}** (не считая ключа `review_id` и цели `review_count`).",
        "",
        "## Колонки витрины",
        "",
        "| Колонка | Тип | Источник | Как получена | Модель |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]
    kept_set = set(kept_cols) | {"review_id", "review_count"}
    for m in meta:
        if m["name"] in kept_set:
            lines.append(
                f"| `{m['name']}` | `{m['dtype']}` | {m['source']} | {m['desc']} | {m['for_model']} |"
            )

    lines.extend(
        [
            "",
            "## Отброшенные при отборе колонки",
            "",
            "| Колонка | Источник | Причина исключения |",
            "| :--- | :--- | :--- |",
        ]
    )
    for d in dropped:
        lines.append(f"| `{d['name']}` | {d['source']} | {d['reason']} |")

    FEATURES_MD_PATH.write_text("\n".join(lines) + "\n", encoding="utf-8")


# Список из 7 исходных полей, которые приходят в POST /predict и вводятся в окне Tkinter
API_RAW_FIELDS = [
    "state",
    "business_stars",
    "stars",
    "useful",
    "is_open",
    "date",
    "text",
]


def build_api_features(
    df: pd.DataFrame,
    state_counts: dict[str, int] | None = None,
) -> pd.DataFrame:
    """
    Строит таблицу признаков для API-модели из 7 исходных полей записи.
    Используется и при обучении в src/models.py, и при прогнозе в src/api/service.py,
    чтобы признаки считались абсолютно одинаково.
    """
    feat = pd.DataFrame(index=df.index)

    # 1. Исходные числовые поля
    feat["stars"] = df["stars"].astype("int8")
    feat["useful"] = df["useful"].astype("int32")
    feat["business_stars"] = df["business_stars"].astype("float32")
    feat["is_open"] = df["is_open"].astype("int8")

    # 2. Признаки из даты
    dt = pd.to_datetime(df["date"])
    feat["year"] = dt.dt.year.astype("int16")
    feat["month"] = dt.dt.month.astype("int8")
    feat["quarter"] = dt.dt.quarter.astype("int8")
    feat["dayofweek"] = dt.dt.dayofweek.astype("int8")
    feat["is_weekend"] = (dt.dt.dayofweek >= 5).astype("int8")

    # 3. Категория группы (штат) и агрегат по группе из витрины
    state_series = df["state"].astype(str)
    feat["state"] = state_series
    if state_counts is None:
        # При обучении считаем число записей по штатам на входном наборе
        counts_map = state_series.value_counts().to_dict()
    else:
        counts_map = state_counts
    default_cnt = int(np.median(list(counts_map.values()))) if counts_map else 0
    feat["state_records_count"] = (
        state_series.map(counts_map).fillna(default_cnt).astype("int32")
    )

    # 4. Признаки из текста отзыва
    txt = df["text"].fillna("").astype(str)
    txt_lower = txt.str.lower()
    text_len = txt.str.len().astype("int32")
    word_count = txt.str.split().str.len().astype("int32")

    feat["text_len"] = text_len
    feat["word_count"] = word_count
    feat["avg_word_len"] = (text_len / (word_count + 1)).astype("float32")
    feat["excl_count"] = txt.str.count("!").astype("int16")
    feat["upper_ratio"] = (txt.str.count(r"[A-Z]") / (text_len + 1)).astype("float32")
    feat["money_count"] = txt.str.count(MONEY_RE).astype("int16")
    feat["time_count"] = txt.str.count(TIME_RE).astype("int16")

    for kw in ["food", "service", "great", "wait", "recommend"]:
        feat[f"has_{kw}"] = txt_lower.str.contains(rf"\b{kw}\b", regex=True).astype(
            "int8"
        )

    return feat


if __name__ == "__main__":
    print(f"Чтение {CLEAN_DATA_PATH} ...")
    df_clean = pd.read_parquet(CLEAN_DATA_PATH)
    feat_df, t7, dropped_list = build_feature_mart(df_clean, save=True)
    print(
        f"Витрина сохранена: {FEATURES_PATH} ({feat_df.shape[0]:,} строк × {feat_df.shape[1]} столбцов)"
    )
    print(f"Описание сохранено: {FEATURES_MD_PATH}")
    print("\nСостав витрины (Таблица 7):")
    print(t7.to_string(index=False))
