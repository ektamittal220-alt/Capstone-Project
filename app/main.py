"""FastAPI service: a thin web layer over app/serving.py.

Run (from the repository root):   PYTHONPATH=. uvicorn app.main:app --host 0.0.0.0 --port 8000
Docs: http://localhost:8000/docs

All logic (loading, prediction, logging, metrics) lives in app/serving.py. Both saved pipelines start with build_features, so training and
serving use exactly the same code (no training-serving skew) and the training-set restaurant counts travel inside the pickled pipeline.
"""
from contextlib import asynccontextmanager
from typing import Literal

from fastapi import FastAPI, HTTPException
from fastapi.encoders import jsonable_encoder
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.serving import STATE, InvalidInput


@asynccontextmanager
async def lifespan(app):
    STATE.load()               # models are loaded ONCE, at start-up, from models/
    yield


app = FastAPI(title="Order Intelligence API", version="1.0.0", lifespan=lifespan)


class OrderIn(BaseModel):
    """One order at order time. Extra fields are rejected (so identifiers or other personal data cannot be sent by mistake)."""
    model_config = ConfigDict(extra="forbid")
    order_ts: str = Field(pattern=r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}(:\d{2})?$", examples=["2026-03-14 19:30"])
    restaurant_id: int = Field(ge=1)
    city: Literal["Bengaluru", "Mumbai", "Delhi", "Hyderabad", "Pune"]
    items: int = Field(ge=1)
    order_value_inr: float = Field(gt=0)
    distance_km: float = Field(gt=0)
    rider_load: float = Field(ge=0)
    weather: Literal["clear", "rain", "heavy_rain"]
    payment_mode: Literal["upi", "card", "cod", "wallet"]
    promo_used: Literal[0, 1]


class QuestionIn(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=1, max_length=1000)


@app.exception_handler(RequestValidationError)
def on_validation_error(request, exc):
    """Count rejected prediction requests as errors, then answer 422 exactly like FastAPI's default handler."""
    if request.url.path.startswith(("/predict", "/support")):
        STATE.metrics.record_error(request.url.path)
    return JSONResponse(status_code=422, content={"detail": jsonable_encoder(exc.errors())})


@app.get("/")
def root():
    return {"message": "Welcome to the Order Intelligence API. See /docs for the endpoints."}


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/info")
def info():
    return STATE.info()


@app.get("/metrics")
def metrics():
    return STATE.metrics.snapshot()


@app.post("/predict/eta")
def predict_eta(order: OrderIn):
    try:
        return STATE.predict_eta(order.model_dump())
    except InvalidInput as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/predict/cancel-risk")
def predict_cancel_risk(order: OrderIn):
    try:
        return STATE.predict_cancel(order.model_dump())
    except InvalidInput as exc:
        raise HTTPException(status_code=422, detail=str(exc))


@app.post("/support/ask")
def support_ask(body: QuestionIn):
    return STATE.support_ask(body.question)
