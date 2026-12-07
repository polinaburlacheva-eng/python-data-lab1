from pathlib import Path
import json

import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyRegressor, DummyClassifier
from sklearn.linear_model import Ridge, LogisticRegression
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier

from sklearn.model_selection import StratifiedKFold

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    f1_score,
    accuracy_score,
    confusion_matrix,
    classification_report
)

from sklearn.tree import DecisionTreeRegressor, DecisionTreeClassifier
from sklearn.inspection import permutation_importance


BASE_DIR = Path(__file__).resolve().parent.parent
FEATURES_PATH = BASE_DIR / "data" / "processed" / "features.parquet"
CLEAN_PATH = BASE_DIR / "data" / "processed" / "clean.parquet"
MODELS_DIR = BASE_DIR / "models"


def get_preprocessor(X):
    """Создаёт подготовку числовых и категориальных признаков."""

    numeric_cols = X.select_dtypes(include=np.number).columns.tolist()
    category_cols = X.select_dtypes(
        include=["object", "category", "bool"]
    ).columns.tolist()

    transformers = []

    if numeric_cols:
        numeric_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(
            ("num", numeric_pipeline, numeric_cols)
        )

    if category_cols:
        category_pipeline = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(
            ("cat", category_pipeline, category_cols)
        )

    return ColumnTransformer(transformers)


def run_regression(features):
    target = "price"

    excluded = {"appid", "price", "windows"}

    X = features.drop(columns=list(excluded), errors="ignore")
    y = pd.to_numeric(features[target], errors="coerce")

    valid = y.notna()
    X = X.loc[valid]
    y = y.loc[valid]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    models = {
        "Baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyRegressor(strategy="median"))
        ]),

        "Ridge": Pipeline([
            ("prep", get_preprocessor(X_train)),
            ("model", Ridge(alpha=1.0))
        ]),

        "RandomForest": Pipeline([
            ("prep", get_preprocessor(X_train)),
            ("model", RandomForestRegressor(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ))
        ])
    }

    results = []
    fitted_models = {}

    for name, model in models.items():
        cv_scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="neg_mean_absolute_error",
            n_jobs=-1
        )

        model.fit(X_train, y_train)

        y_pred = model.predict(X_test)

        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)

        results.append({
            "Model": name,
            "CV MAE": -cv_scores.mean(),
            "CV MAE std": cv_scores.std(),
            "Test MAE": mae,
            "Test RMSE": rmse,
            "Test R2": r2
        })

        fitted_models[name] = model

    results_df = pd.DataFrame(results)

    return {
        "table": results_df,
        "models": fitted_models,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }



def run_classification(features, clean):
    """Обучает baseline, LogisticRegression и RandomForest для жанров."""

    genres_data = clean[["appid", "genres"]].copy()

    data = features.merge(
        genres_data,
        on="appid",
        how="left",
        validate="one_to_one"
    )

    data["genres"] = data["genres"].fillna("Не указано")

    top_genres = data["genres"].value_counts().head(10).index

    data["genre_target"] = np.where(
        data["genres"].isin(top_genres),
        data["genres"],
        "Другие"
    )

    excluded = {
        "appid",
        "price",
        "windows",
        "genres",
        "genre_target",
        "genres_freq"
    }

    X = data.drop(
        columns=[c for c in excluded if c in data.columns]
    )

    X = X.select_dtypes(include=np.number)

    y = data["genre_target"]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    models = {
        "Baseline": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", DummyClassifier(strategy="most_frequent"))
        ]),
        "LogisticRegression": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
            ("model", LogisticRegression(
                max_iter=1000,
                random_state=42
            ))
        ]),
        "RandomForest": Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("model", RandomForestClassifier(
                n_estimators=100,
                random_state=42,
                n_jobs=-1
            ))
        ])
    }

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    rows = []
    fitted = {}

    for name, pipeline in models.items():
        cv_scores = cross_val_score(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring="f1_macro",
            n_jobs=-1
        )

        pipeline.fit(X_train, y_train)

        predictions = pipeline.predict(X_test)

        rows.append({
            "Задача": "Классификация",
            "Модель": name,
            "CV F1 среднее": cv_scores.mean(),
            "CV F1 разброс": cv_scores.std(),
            "Test F1 macro": f1_score(
                y_test,
                predictions,
                average="macro"
            ),
            "Test Accuracy": accuracy_score(
                y_test,
                predictions
            )
        })

        fitted[name] = pipeline

    return {
        "table": pd.DataFrame(rows),
        "models": fitted,
        "X_train": X_train,
        "X_test": X_test,
        "y_train": y_train,
        "y_test": y_test
    }


def main():
    features = pd.read_parquet(FEATURES_PATH) 
    clean = pd.read_parquet(CLEAN_PATH)


    regression = run_regression(features) 
    classification = run_classification(features, clean)
    print("Регрессия:")
    print(regression["table"].to_string(index=False))

    print("\nКлассификация:")
    print(classification["table"].to_string(index=False))


if __name__ == "__main__":
    main()
 