"""REST API. All the logic lives in predict.py and optimizer.py."""

from __future__ import annotations

import hmac
import logging
import os
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, HTTPException, Request, Security
from fastapi.security import APIKeyHeader
from pydantic import BaseModel, ConfigDict, Field

from . import __version__
from .data import HIGH, LOW, SchemaError
from .monitoring import log_prediction
from .optimizer import BudgetError
from .predict import ModelUnavailableError, Predictor

logger = logging.getLogger(__name__)

Amount = Annotated[float, Field(ge=LOW, le=HIGH, description="Thousand USD")]


class Budget(BaseModel):
    """Advertising budget of one market."""

    model_config = ConfigDict(
        extra="forbid", json_schema_extra={"example": {"tv": 150, "radio": 20, "newspaper": 25}}
    )

    tv: Amount
    radio: Amount
    newspaper: Amount

    def to_record(self) -> dict[str, float]:
        return {"TV": self.tv, "Radio": self.radio, "Newspaper": self.newspaper}


class Limit(BaseModel):
    """Lowest and highest budget accepted for one channel."""

    model_config = ConfigDict(extra="forbid")

    min: Amount
    max: Amount


class Limits(BaseModel):
    """Optional limits; a missing channel uses its observed range."""

    model_config = ConfigDict(extra="forbid")

    tv: Limit | None = None
    radio: Limit | None = None
    newspaper: Limit | None = None

    def to_record(self) -> dict[str, tuple[float, float]]:
        given = {"TV": self.tv, "Radio": self.radio, "Newspaper": self.newspaper}
        return {c: (v.min, v.max) for c, v in given.items() if v is not None}


class OptimizeIn(BaseModel):
    """Current budget, and optionally another total and limits per channel."""

    model_config = ConfigDict(
        extra="forbid",
        json_schema_extra={
            "example": {
                "current": {"tv": 150, "radio": 20, "newspaper": 25},
                "total_budget": 195,
                "limits": {"radio": {"min": 10, "max": 40}},
            }
        },
    )

    current: Budget
    total_budget: Amount | None = Field(default=None, description="Default: the current total")
    limits: Limits = Limits()


class PredictionOut(BaseModel):
    """Forecast, 80 % interval and warnings."""

    estimate: float
    lower: float
    upper: float
    unit: str
    model_version: str
    warnings: list[str]


class OptimizeOut(BaseModel):
    """Recommended allocation compared with the current one."""

    current: dict[str, float]
    recommended: dict[str, float]
    total_budget: float
    current_forecast: PredictionOut
    recommended_forecast: PredictionOut
    gain: float
    gain_low: float
    gain_high: float
    clear_gain: bool
    note: str


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    try:
        app.state.predictor = Predictor.load()
    except ModelUnavailableError as exc:
        logger.error("%s", exc)
        app.state.predictor = None
    yield


app = FastAPI(
    title="Sales prediction API",
    version=__version__,
    description="Educational model. Associations, not proof of cause.",
    lifespan=lifespan,
)

_key_header = APIKeyHeader(name="X-API-Key", auto_error=False)


def check_api_key(key: Annotated[str | None, Security(_key_header)]) -> None:
    """Active only when the API_KEY environment variable is set."""
    expected = os.environ.get("API_KEY", "")
    if expected and not hmac.compare_digest((key or "").encode(), expected.encode()):
        raise HTTPException(status_code=401, detail="Missing or invalid X-API-Key header.")


def get_predictor(request: Request) -> Predictor:
    if request.app.state.predictor is None:
        raise HTTPException(status_code=503, detail="Model unavailable. Run `make train`.")
    return request.app.state.predictor


Model = Annotated[Predictor, Depends(get_predictor)]


@app.get("/health")
def health(model: Model) -> dict[str, str]:
    """Service state and model version; 503 when no model is loaded."""
    return {"status": "ok", "model_version": model.version}


@app.get("/model-info", dependencies=[Depends(check_api_key)])
def model_info(model: Model) -> dict:
    """Metrics, training date and validity domain."""
    return model.info()


@app.post("/predict", dependencies=[Depends(check_api_key)])
def predict(budget: Budget, model: Model) -> PredictionOut:
    """Forecast the sales of one market."""
    record = budget.to_record()
    result = model.predict_one(record)
    log_prediction(record, result)
    return PredictionOut(**result.to_dict())


@app.post("/optimize", dependencies=[Depends(check_api_key)])
def optimize(request: OptimizeIn, model: Model) -> OptimizeOut:
    """Allocate a total budget between channels, inside the observed domain."""
    try:
        result = model.optimise_budget(
            request.current.to_record(), request.total_budget, request.limits.to_record()
        )
    except (BudgetError, SchemaError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return OptimizeOut(**result.to_dict())
