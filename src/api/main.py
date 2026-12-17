from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException

from src.api import service
from src.api.schemas import GameFeatures, PredictResponse

from fastapi import FastAPI, HTTPException, Query

@asynccontextmanager
async def lifespan(app: FastAPI):
    service.load()
    yield


app = FastAPI(
    title="Steam Games Service",
    lifespan=lifespan
)


@app.get("/health")
def health():
    return service.health()


@app.get("/groups/{name}/stats")
def group_stats(name: str):
    result = service.group_stats(name)

    if result is None:
        raise HTTPException(
            status_code=404,
            detail="Группа не найдена"
        )

    return result


@app.get("/features/top")
def top_features(limit: int = Query(default=10, ge=1, le=10)):
    return service.top_features(limit)


@app.post("/predict", response_model=PredictResponse)
def predict(features: GameFeatures):
    try:
        return service.predict(features.model_dump())
    except RuntimeError as error:
        raise HTTPException(status_code=503, detail=str(error))
