import numpy as np
import pandas as pd
from sklearn.cluster import DBSCAN, KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def prepare_clustering_data(
    feat_df: pd.DataFrame, sample_size: int = 30_000, seed: int = 42
) -> tuple[pd.DataFrame, np.ndarray, list[str]]:
    """
    Шаг 9: Берёт случайную выборку и стандартизирует числовые признаки
    (без ключа review_id, цели review_count и категориального state).
    """
    sample_df = feat_df.sample(
        n=min(sample_size, len(feat_df)), random_state=seed
    ).copy()
    exclude = {"review_id", "review_count", "state"}
    num_cols = [
        c
        for c in sample_df.columns
        if c not in exclude and pd.api.types.is_numeric_dtype(sample_df[c])
    ]
    X_scaled = StandardScaler().fit_transform(sample_df[num_cols].fillna(0))
    return sample_df, X_scaled, num_cols


def evaluate_kmeans(
    X_scaled: np.ndarray, k_range=range(2, 11), seed: int = 42
) -> pd.DataFrame:
    """
    Шаг 9: Перебирает k от 2 до 10, считает инерцию и силуэт (на подвыборке 10 000).
    """
    rows = []
    for k in k_range:
        km = KMeans(n_clusters=k, n_init=10, random_state=seed)
        labels = km.fit_predict(X_scaled)
        sil = silhouette_score(X_scaled, labels, sample_size=10_000, random_state=seed)
        rows.append(
            {
                "k": k,
                "Инерция": round(float(km.inertia_), 1),
                "Силуэт": round(float(sil), 4),
            }
        )
    return pd.DataFrame(rows)


def evaluate_dbscan(
    X_scaled: np.ndarray, eps: float = 4.5, min_samples: int = 20, seed: int = 42
) -> dict:
    """
    Шаг 9: Запускает DBSCAN и считает число кластеров, долю шума и силуэт без шума.
    """
    db = DBSCAN(eps=eps, min_samples=min_samples, n_jobs=-1)
    labels = db.fit_predict(X_scaled)

    noise_share = float((labels == -1).mean() * 100)
    unique_clusters = [c for c in set(labels) if c != -1]
    n_clusters = len(unique_clusters)

    if n_clusters >= 2:
        mask = labels != -1
        sil = float(
            silhouette_score(
                X_scaled[mask],
                labels[mask],
                sample_size=min(10_000, int(mask.sum())),
                random_state=seed,
            )
        )
    else:
        sil = float("nan")

    return {
        "eps": eps,
        "Кластеров": n_clusters,
        "Силуэт": round(sil, 4) if not np.isnan(sil) else "-",
        "Доля шума, %": round(noise_share, 2),
    }


def fit_kmeans_and_pca(
    X_scaled: np.ndarray, k: int = 4, seed: int = 42
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Шаг 10: Обучает итоговый KMeans и строит 2 главные компоненты PCA.
    """
    km = KMeans(n_clusters=k, n_init=10, random_state=seed)
    labels = km.fit_predict(X_scaled)

    pca = PCA(n_components=2, random_state=seed)
    coords = pca.fit_transform(X_scaled)
    return labels, km.cluster_centers_, coords, pca.explained_variance_ratio_


def build_cluster_passport(
    sample_df: pd.DataFrame,
    X_scaled: np.ndarray,
    num_cols: list[str],
    labels: np.ndarray,
    target_col: str = "review_count",
) -> pd.DataFrame:
    """
    Шаг 10: Считает для каждого кластера размер (%), топ-3 отличительных признака
    в стандартизованных единицах (z-отклонение от общего среднего) и медиану цели.
    """
    z_df = pd.DataFrame(X_scaled, columns=num_cols, index=sample_df.index)
    z_df["cluster"] = labels

    rows = []
    total = len(sample_df)
    for cl in sorted(np.unique(labels)):
        mask = labels == cl
        size_pct = mask.sum() / total * 100
        med_target = float(sample_df.loc[mask, target_col].median())

        means = z_df.loc[mask, num_cols].mean()
        top_feats = means.abs().sort_values(ascending=False).head(3).index
        desc_parts = []
        for f in top_feats:
            val = means[f]
            direction = "выше среднего" if val > 0 else "ниже среднего"
            desc_parts.append(f"{f} ({direction}, {val:+.2f}σ)")

        rows.append(
            {
                "Кластер": int(cl),
                "Размер, %": round(float(size_pct), 2),
                "Отличительные признаки": "; ".join(desc_parts),
                "Медиана цели": round(med_target, 1),
            }
        )
    return pd.DataFrame(rows)
