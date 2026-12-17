
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

from src.api import config


FEATURES = [
    "discount",
    "dlc_count",
    "positive",
    "negative",
    "achievements",
    "average_playtime_forever",
]

TARGET = "price"


def main():
    data = pd.read_parquet(config.FEATURES_PATH)

    X = data[FEATURES]
    y = data[TARGET]

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42
    )

    model = Pipeline([
        ("imputer", SimpleImputer(strategy="median")),
        ("model", RandomForestRegressor(
            n_estimators=100,
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)
    mae = mean_absolute_error(y_test, predictions)

    models_dir = Path("models")
    models_dir.mkdir(exist_ok=True)

    joblib.dump(model, models_dir / "api_regressor.joblib")

    print(f"Количество признаков: {len(FEATURES)}")
    print(f"MAE на тестовой выборке: {mae:.4f}")
    print("Модель сохранена: models/api_regressor.joblib")


if __name__ == "__main__":
    main()
