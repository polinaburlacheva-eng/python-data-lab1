
import json

import joblib
import pandas as pd
import pytest
from sklearn.dummy import DummyRegressor

from src.api import config


@pytest.fixture
def api_env(tmp_path, monkeypatch):
    data = pd.DataFrame({
        "appid": [1, 2, 3],
        "price": [10.0, 20.0, 30.0],
        "windows": [True, True, False],
        "discount": [10, 5, 0],
        "dlc_count": [1, 2, 0],
        "positive": [100, 200, 300],
        "negative": [10, 20, 30],
        "achievements": [5, 10, 15],
        "average_playtime_forever": [60.0, 120.0, 180.0]
    })

    features_path = tmp_path / "features.parquet"
    data.to_parquet(features_path)

    importance_path = tmp_path / "importance.json"
    importance = {
        "regression": [
            {"feature": "discount", "importance": 0.5},
            {"feature": "positive", "importance": 0.3},
            {"feature": "negative", "importance": 0.2}
        ]
    }

    with open(importance_path, "w", encoding="utf-8") as file:
        json.dump(importance, file)

    features = [
        "discount",
        "dlc_count",
        "positive",
        "negative",
        "achievements",
        "average_playtime_forever"
    ]

    model = DummyRegressor(strategy="constant", constant=5.0)
    model.fit(data[features], data["price"])

    model_path = tmp_path / "api_regressor.joblib"
    joblib.dump(model, model_path)

    monkeypatch.setattr(config, "FEATURES_PATH", features_path)
    monkeypatch.setattr(config, "MODEL_PATH", model_path)
    monkeypatch.setattr(config, "IMPORTANCE_PATH", importance_path)

    return data
