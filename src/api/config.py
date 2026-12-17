
import os
from pathlib import Path


# Корневая папка проекта
BASE_DIR = Path(__file__).resolve().parents[2]

# Пути к файлам (можно изменить через переменные окружения)
FEATURES_PATH = Path(
    os.getenv(
        "FEATURES_PATH",
        str(BASE_DIR / "data" / "processed" / "features.parquet")
    )
)

MODEL_PATH = Path(
    os.getenv(
        "MODEL_PATH",
        str(BASE_DIR / "models" / "api_regressor.joblib")
    )
)

IMPORTANCE_PATH = Path(
    os.getenv(
        "IMPORTANCE_PATH",
        str(BASE_DIR / "models" / "importance.json")
    )
)
