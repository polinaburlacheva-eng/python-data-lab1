from pydantic import BaseModel, Field, ConfigDict

class GameFeatures(BaseModel):
    discount: int = Field(ge=0, le=100)
    dlc_count: int = Field(ge=0)
    positive: int = Field(ge=0)
    negative: int = Field(ge=0)
    achievements: int = Field(ge=0)
    average_playtime_forever: float = Field(ge=0)
    model_config = ConfigDict(extra="forbid")


class PredictResponse(BaseModel):
    predicted_price: float
