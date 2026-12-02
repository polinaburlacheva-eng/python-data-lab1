
from pathlib import Path
import re
from collections import Counter

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer


BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "processed" / "clean.parquet"
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features.parquet"

# Регулярные выражения для поиска сущностей в описаниях игр
MONEY_RE = re.compile(
    r"\$[\d,.]+|\b\d+[\d,.]*\s?(?:usd|eur|rub|руб)\b",
    re.IGNORECASE
)
EMAIL_RE = re.compile(
    r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
)
NUMBER_RE = re.compile(r"\b\d+(?:[.,]\d+)?\s?(?:gb|mb|hours?|fps)\b",
                       re.IGNORECASE)

TOKEN_RE = re.compile(r"[a-zа-яё]+", re.IGNORECASE)

STOP_WORDS = {
    "the", "and", "for", "with", "you", "your", "are", "this",
    "that", "from", "have", "will", "can", "into", "not",
    "это", "как", "для", "или", "что", "при", "над", "под",
    "его", "она", "они", "мы", "вы", "все", "так", "но"
}


def clean_text(value):
    """Приводит текст к единому виду."""
    if pd.isna(value):
        return ""

    text = str(value).lower().replace("ё", "е")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"[^a-zа-я0-9\s]", " ", text)
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def tokenize(value):
    """Разбивает текст на слова и удаляет стоп-слова."""
    words = TOKEN_RE.findall(clean_text(value))

    return [
        word for word in words
        if word not in STOP_WORDS and len(word) > 2
    ]


def analyze_text(df):
    """Частоты, биграммы, сущности, слова во времени и TF-IDF."""

    text_col = next(
        (c for c in ["about_the_game", "short_description", "name"]
         if c in df.columns),
        None
    )

    if text_col is None:
        raise ValueError("Не найден подходящий текстовый столбец.")

    group_col = "genres" if "genres" in df.columns else None

    text = df[text_col].fillna("").astype(str)
    cleaned = text.map(clean_text)
    token_lists = cleaned.map(tokenize)

    # Частотный словарь и биграммы
    word_counts = Counter()
    bigram_counts = Counter()

    for words in token_lists:
        word_counts.update(words)
        bigram_counts.update(zip(words, words[1:]))

    word_table = pd.DataFrame(
        word_counts.most_common(30),
        columns=["word", "frequency"]
    )

    bigram_table = pd.DataFrame(
        [
            (" ".join(pair), count)
            for pair, count in bigram_counts.most_common(30)
        ],
        columns=["bigram", "frequency"]
    )

    # Поиск сущностей регулярными выражениями
    entities = pd.DataFrame({
        "money_count": text.str.count(MONEY_RE),
        "email_count": text.str.count(EMAIL_RE),
        "number_count": text.str.count(NUMBER_RE)
    })

    # Доля записей с пятью наиболее частыми словами по годам
    temporal = pd.DataFrame(index=df.index)
    temporal["release_date"] = pd.to_datetime(
        df["release_date"], errors="coerce"
    ) if "release_date" in df.columns else pd.NaT

    top_words = [word for word, _ in word_counts.most_common(5)]
    temporal["period"] = temporal["release_date"].dt.year

    for word in top_words:
        temporal[word] = token_lists.map(
            lambda words: int(word in words)
        )

    if temporal["period"].notna().any():
        word_by_year = (
            temporal.dropna(subset=["period"])
            .groupby("period")[top_words]
            .mean()
            .mul(100)
            .round(2)
        )
    else:
        word_by_year = pd.DataFrame()

    # TF-IDF: характерные слова для групп жанров
    tfidf_result = {}

    if group_col is not None:
        valid = cleaned.str.len() > 0
        text_for_tfidf = cleaned[valid]
        groups = df.loc[valid, group_col].fillna("Unknown").astype(str)

        if len(text_for_tfidf) > 1:
            vectorizer = TfidfVectorizer(
                max_features=3000,
                min_df=2,
                max_df=0.95
            )
            matrix = vectorizer.fit_transform(text_for_tfidf)
            terms = np.array(vectorizer.get_feature_names_out())

            for group in groups.value_counts().head(3).index:
                mask = groups.eq(group).to_numpy()

                group_mean = np.asarray(
                    matrix[mask].mean(axis=0)
                ).ravel()

                total_mean = np.asarray(
                    matrix.mean(axis=0)
                ).ravel()

                difference = group_mean - total_mean
                top_indices = np.argsort(difference)[::-1][:5]

                tfidf_result[group] = [
                    (terms[i], round(float(difference[i]), 4))
                    for i in top_indices
                ]

    return {
        "text_col": text_col,
        "words": word_table,
        "bigrams": bigram_table,
        "entities": entities,
        "word_by_year": word_by_year,
        "tfidf": tfidf_result,
        "top_words": top_words
    }


def build_features(df):
    """Формирует витрину признаков из таблицы Steam Games."""

    result = pd.DataFrame(index=df.index)

    # Ключ записи
    if "appid" in df.columns:
        result["appid"] = df["appid"]

    # Целевая переменная для регрессии
    if "price" in df.columns:
        result["price"] = pd.to_numeric(df["price"], errors="coerce")

    # Группа для классификации и сравнения кластеров
    if "windows" in df.columns:
        result["windows"] = df["windows"]

    # Источник 1. Категории
    category_candidates = [
        "genres", "categories", "developers", "publishers"
    ]

    for col in category_candidates:
        if col not in df.columns:
            continue

        values = df[col].fillna("Unknown").astype(str)

        # Частотное кодирование
        frequencies = values.value_counts(normalize=True)
        result[f"{col}_freq"] = values.map(frequencies).astype(float)

    # Источник 2. Дата
    if "release_date" in df.columns:
        dates = pd.to_datetime(df["release_date"], errors="coerce")

        result["release_year"] = dates.dt.year
        result["release_month"] = dates.dt.month
        result["release_dayofweek"] = dates.dt.dayofweek
        result["release_is_weekend"] = (
            dates.dt.dayofweek >= 5
        ).where(dates.notna()).astype("float")

        first_date = dates.min()
        result["days_from_start"] = (
            dates - first_date
        ).dt.days

    # Источник 3. Агрегаты по группе
    group_col = "genres" if "genres" in df.columns else None
    numeric_for_group = "peak_ccu" if "peak_ccu" in df.columns else None

    if group_col and numeric_for_group:
        groups = df[group_col].fillna("Unknown").astype(str)
        values = pd.to_numeric(
            df[numeric_for_group], errors="coerce"
        )

        group_size = groups.map(groups.value_counts())
        group_median = values.groupby(groups).transform("median")

        result["genre_group_size"] = group_size
        result["genre_peak_ccu_median"] = group_median
        result["peak_ccu_deviation"] = values - group_median

    # Источник 4. Текст
    text_col = next(
        (c for c in ["about_the_game", "short_description", "name"]
         if c in df.columns),
        None
    )

    if text_col:
        original_text = df[text_col].fillna("").astype(str)
        cleaned = original_text.map(clean_text)
        token_lists = cleaned.map(tokenize)

        result["text_length"] = original_text.str.len()
        result["text_word_count"] = token_lists.map(len)

        result["text_money_count"] = original_text.str.count(MONEY_RE)
        result["text_email_count"] = original_text.str.count(EMAIL_RE)
        result["text_number_count"] = original_text.str.count(NUMBER_RE)

        for word in ["game", "player", "world", "story", "online"]:
            result[f"text_has_{word}"] = token_lists.map(
                lambda words: int(word in words)
            )

    # Исходные числовые признаки
    numeric_candidates = [
        "required_age", "discount", "dlc_count",
        "metacritic_score", "user_score",
        "positive", "negative", "achievements",
        "recommendations", "peak_ccu",
        "average_playtime_forever",
        "average_playtime_two_weeks",
        "median_playtime_forever",
        "median_playtime_two_weeks"
    ]

    for col in numeric_candidates:
        if col in df.columns:
            result[col] = pd.to_numeric(df[col], errors="coerce")

    # Удаляем почти постоянные признаки.
    # Ключ и цели не участвуют в отборе.
    protected = {"appid", "price", "windows"}
    feature_cols = [
        col for col in result.columns if col not in protected
    ]

    dropped = []

    for col in feature_cols:
        if result[col].nunique(dropna=False) <= 1:
            dropped.append((col, "Постоянный признак"))
            result = result.drop(columns=col)

    # Удаляем признаки, у которых одно значение занимает более 95%.
    for col in list(result.columns):
        if col in protected:
            continue

        shares = result[col].value_counts(
            normalize=True, dropna=False
        )

        if len(shares) and shares.iloc[0] > 0.95:
            dropped.append((col, "Более 95% одного значения"))
            result = result.drop(columns=col)

    # Корреляционный отбор числовых признаков.
    numeric_cols = [
        col for col in result.select_dtypes(include=np.number).columns
        if col not in protected
    ]

    if len(numeric_cols) > 1:
        corr = result[numeric_cols].corr().abs()
        upper = corr.where(
            np.triu(np.ones(corr.shape), k=1).astype(bool)
        )

        to_drop = [
            col for col in upper.columns
            if (upper[col] > 0.9).any()
        ]

        for col in to_drop:
            dropped.append((col, "Корреляция с другим признаком > 0.9"))
            result = result.drop(columns=col)

    return result, dropped


def main():
    df = pd.read_parquet(DATA_PATH)

    features, dropped = build_features(df)

    FEATURES_PATH.parent.mkdir(parents=True, exist_ok=True)
    features.to_parquet(FEATURES_PATH, index=False)

    print("Витрина сохранена:", FEATURES_PATH)
    print("Размер витрины:", features.shape)
    print("Отброшенные признаки:", dropped)


if __name__ == "__main__":
    main()


