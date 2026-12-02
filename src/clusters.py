from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.cluster import KMeans, DBSCAN
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import silhouette_score
from sklearn.neighbors import NearestNeighbors
from sklearn.decomposition import PCA


BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features.parquet"


def prepare_cluster_data(features):
    """Подготавливает числовые признаки для кластеризации."""

    excluded = {"appid", "price", "windows"}

    numeric_cols = [
        col for col in features.select_dtypes(include=np.number).columns
        if col not in excluded
    ]

    X = features[numeric_cols].replace([np.inf, -np.inf], np.nan)

    # Заполняем пропуски медианами и стандартизируем признаки.
    imputer = SimpleImputer(strategy="median")
    scaler = StandardScaler()

    X_imputed = imputer.fit_transform(X)
    X_scaled = scaler.fit_transform(X_imputed)

    return X_scaled, numeric_cols, imputer, scaler




def evaluate_kmeans(X, sample_size=2000):
    """Перебирает k от 2 до 10.
    KMeans обучается на полном датасете,
    силуэт рассчитывается на подвыборке.
    """

    rng = np.random.default_rng(42)
    rows = []

    for k in range(2, 11):

        model = KMeans(
            n_clusters=k,
            n_init=10,
            random_state=42
        )

        # Обучаем модель на полном датасете
        labels = model.fit_predict(X)

        # Формируем выборку для расчёта силуэта
        unique_labels = np.unique(labels)
        selected_indices = []

        # Сначала берём объекты из каждого кластера
        for cluster_id in unique_labels:
            cluster_indices = np.where(labels == cluster_id)[0]

            count = min(
                len(cluster_indices),
                max(2, sample_size // k)
            )

            selected = rng.choice(
                cluster_indices,
                size=count,
                replace=False
            )

            selected_indices.extend(selected)

        selected_indices = np.array(selected_indices)

        X_silhouette = X[selected_indices]
        labels_silhouette = labels[selected_indices]

        if len(np.unique(labels_silhouette)) >= 2:
            score = silhouette_score(
                X_silhouette,
                labels_silhouette
            )
        else:
            score = np.nan

        rows.append({
            "Метод": f"KMeans, k={k}",
            "Кластеров": k,
            "Инерция": model.inertia_,
            "Силуэт": score,
            "Доля шума": np.nan
        })

        print(f"k={k}:")
        print(
            pd.Series(labels)
            .value_counts()
            .sort_index()
            .to_string()
        )

    return pd.DataFrame(rows)





def find_dbscan(X, sample_size=5000):
    """Подбирает eps для DBSCAN при доле шума не более 20%."""

    rng = np.random.default_rng(42)

    # Уменьшенная выборка для экономии памяти
    if len(X) > sample_size:
        indices = rng.choice(len(X), sample_size, replace=False)
        X_sample = X[indices]
    else:
        X_sample = X

    # Расстояния до шестого соседа
    neighbors = NearestNeighbors(n_neighbors=6)
    distances, _ = neighbors.fit(X_sample).kneighbors(X_sample)

    k_distances = np.sort(distances[:, -1])

    eps_candidates = np.quantile(
        k_distances,
        [0.70, 0.75, 0.80, 0.85, 0.90, 0.95, 0.98, 0.99]
    )

    best = None

    for eps in eps_candidates:

        model = DBSCAN(
            eps=float(eps),
            min_samples=5,
            algorithm="kd_tree"
        )

        labels = model.fit_predict(X_sample)

        noise_share = np.mean(labels == -1)
        cluster_count = len(set(labels) - {-1})

        if noise_share > 0.20 or cluster_count < 2:
            continue

        # Исключаем шум
        valid = labels != -1

        X_valid = X_sample[valid]
        labels_valid = labels[valid]

        # Выборка для расчёта силуэта
        if len(X_valid) > 1000:
            sample_indices = rng.choice(
                len(X_valid),
                1000,
                replace=False
            )

            X_silhouette = X_valid[sample_indices]
            labels_silhouette = labels_valid[sample_indices]
        else:
            X_silhouette = X_valid
            labels_silhouette = labels_valid

        if len(np.unique(labels_silhouette)) < 2:
            continue

        score = silhouette_score(
            X_silhouette,
            labels_silhouette
        )

        candidate = {
            "model": model,
            "eps": float(eps),
            "labels": labels,
            "noise_share": float(noise_share),
            "clusters": int(cluster_count),
            "silhouette": float(score)
        }

        if best is None or score > best["silhouette"]:
            best = candidate

    return best


def main():
    features = pd.read_parquet(FEATURES_PATH)

    X, numeric_cols, imputer, scaler = prepare_cluster_data(features)

    print("Число записей:", len(X))
    print("Число признаков:", len(numeric_cols))

    results = evaluate_kmeans(X)
    print(results)

    dbscan_result = find_dbscan(X)

    if dbscan_result is None:
        print("Не удалось подобрать DBSCAN с двумя кластерами и шумом <= 20%.")
    else:
        print("\nРезультат DBSCAN:")
        print("eps:", dbscan_result["eps"])
        print("Число кластеров:", dbscan_result["clusters"])
        print("Доля шума:", round(dbscan_result["noise_share"] * 100, 2), "%")
        print("Силуэт:", round(dbscan_result["silhouette"], 4))


if __name__ == "__main__":
    main()




def interpret_clusters(features, X_scaled, k):
    """Обучает KMeans и формирует профили кластеров."""

    model = KMeans(
        n_clusters=k,
        n_init=10,
        random_state=42
    )

    labels = model.fit_predict(X_scaled)

    result = features.copy()
    result["cluster"] = labels

    # PCA для визуализации
    pca = PCA(n_components=2)
    components = pca.fit_transform(X_scaled)

    # Названия числовых признаков
    numeric_cols = [
        col for col in features.select_dtypes(include=np.number).columns
        if col not in ["appid", "price", "windows"]
    ]

    # Стандартизированные данные
    scaled_df = pd.DataFrame(
        X_scaled,
        columns=numeric_cols,
        index=features.index
    )

    overall_means = scaled_df.mean()

    profiles = []

    for cluster_id in sorted(result["cluster"].unique()):
        mask = result["cluster"] == cluster_id
        part = result[mask]

        # Средние значения стандартизированных признаков
        cluster_means = scaled_df.loc[mask].mean()
        differences = cluster_means - overall_means

        # 5 наиболее отличающихся признаков
        top_features = differences.abs().sort_values(
            ascending=False
        ).head(5).index

        descriptions = []

        for col in top_features:
            direction = (
                "выше среднего"
                if differences[col] > 0
                else "ниже среднего"
            )
            descriptions.append(f"{col}: {direction}")

        # Медианная цена
        median_price = (
            part["price"].median()
            if "price" in part.columns
            else np.nan
        )

        profiles.append({
            "Кластер": cluster_id,
            "Размер": len(part),
            "Размер, %": round(len(part) / len(result) * 100, 2),
            "Отличительные признаки": "; ".join(descriptions),
            "Медиана price": median_price
        })

    profile_table = pd.DataFrame(profiles)

    # Поиск трех объектов, ближайших к центру каждого кластера
    nearest_records = []

    for cluster_id in range(k):
        center = model.cluster_centers_[cluster_id]

        cluster_indices = np.where(labels == cluster_id)[0]

        distances = np.linalg.norm(
            X_scaled[cluster_indices] - center,
            axis=1
        )

        nearest_positions = np.argsort(distances)[:3]

        for position in nearest_positions:
            original_index = cluster_indices[position]

            record = {
                "Кластер": cluster_id,
                "Расстояние до центра": round(
                    distances[position], 4
                )
            }

            for col in ["appid", "name", "price"]:
                if col in features.columns:
                    record[col] = features.iloc[original_index][col]

            nearest_records.append(record)

    nearest_table = pd.DataFrame(nearest_records)

    # Таблица сопряженности кластеров и жанров
    if "genres" in result.columns:
        cross_table = pd.crosstab(
            result["cluster"],
            result["genres"]
        )
    else:
        cross_table = pd.DataFrame()

    return {
        "model": model,
        "labels": labels,
        "result": result,
        "components": components,
        "explained_variance": pca.explained_variance_ratio_,
        "profiles": profile_table,
        "nearest_records": nearest_table,
        "cross_table": cross_table
    }

