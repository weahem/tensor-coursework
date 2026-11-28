import os
from contextlib import asynccontextmanager
from pathlib import Path

import joblib
import pandas as pd
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from student_schema import FEATURES, THRESHOLD, StudentFeatures


class Prediction(BaseModel):
    dropout_probability: float = Field(ge=0, le=1)
    dropout_predicted: bool


@asynccontextmanager
async def lifespan(app: FastAPI):
    model_path = Path(os.environ.get("MODEL_PATH", "artifacts/model.joblib"))
    if not model_path.is_file():
        raise RuntimeError(f"Model missing at {model_path}. Run python train.py first.")
    app.state.model = joblib.load(model_path)
    yield


app = FastAPI(title="Student Dropout Demo API", version="0.1.0", lifespan=lifespan)

cors_origins = [
    origin.strip() for origin in os.environ.get("CORS_ORIGINS", "").split(",")
    if origin.strip()
]
if cors_origins:
    app.add_middleware(
        CORSMiddleware,
        allow_origins=cors_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict", response_model=Prediction)
def predict(student: StudentFeatures, request: Request) -> Prediction:
    features = pd.DataFrame([student.model_dump()], columns=list(FEATURES))
    probability = float(request.app.state.model.predict_proba(features)[0, 1])
    return Prediction(
        dropout_probability=probability,
        dropout_predicted=probability >= THRESHOLD,
    )
