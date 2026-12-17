
import json
import joblib
import pandas as pd

from src.api import config


FEATURES = [
    "discount",
    "dlc_count",
    "positive",
    "negative",
    "achievements",
    "average_playtime_forever",
]

data = None
model = None
importance = {}
model_loaded = False


def load():
    global data, model, importance, model_loaded

    data = pd.read_parquet(config.FEATURES_PATH)

    with open(config.IMPORTANCE_PATH, "r", encoding="utf-8") as file:
        importance = json.load(file)

    model = None
    model_loaded = False

    if config.MODEL_PATH.exists():
        try:
            model = joblib.load(config.MODEL_PATH)
            model_loaded = True
        except Exception as error:
            print(f"Не удалось загрузить модель: {error}")
    else:
        print(f"Файл модели не найден: {config.MODEL_PATH}")


def model_ready():
    return model_loaded


def health():
    return {
        "status": "ok",
        "model_loaded": model_loaded,
        "rows": len(data) if data is not None else 0,
        "model_version": config.MODEL_PATH.name
    }


def group_stats(name: str):
    if name not in ("True", "False"):
        return None

    group_value = name == "True"
    group = data[data["windows"] == group_value]

    if group.empty:
        return None

    prices = group["price"]

    return {
        "group": name,
        "count": int(len(group)),
        "mean": float(prices.mean()) if prices.notna().any() else None,
        "median": float(prices.median()) if prices.notna().any() else None,
        "missing_fraction": float(prices.isna().mean())
    }


def top_features(limit: int = 10):
    features = importance.get("regression", [])
    return features[:limit]


def predict(features: dict):
    if not model_ready():
        raise RuntimeError("Модель не загружена")

    row = pd.DataFrame([features], columns=FEATURES)
    prediction = model.predict(row)[0]

    return {
        "predicted_price": round(float(prediction), 2)
    }
