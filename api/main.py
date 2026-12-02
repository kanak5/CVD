"""REST API. Run: uvicorn api.main:app --reload   (docs at /docs)"""
from typing import Literal

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.predict import load_artifact, predict_one

app = FastAPI(title="Cardiovascular Disease Detection API", version="1.0")


class Patient(BaseModel):
    Age: int = Field(ge=18, le=100)
    Sex: Literal["M", "F"]
    ChestPainType: Literal["ATA", "NAP", "ASY", "TA"]
    RestingBP: float = Field(ge=0, le=300)
    Cholesterol: float = Field(ge=0, le=700)
    FastingBS: Literal[0, 1]
    RestingECG: Literal["Normal", "ST", "LVH"]
    MaxHR: float = Field(gt=0, le=250)
    ExerciseAngina: Literal["N", "Y"]
    Oldpeak: float = Field(ge=-3, le=8)
    ST_Slope: Literal["Up", "Flat", "Down"]


@app.get("/health")
def health():
    try:
        art = load_artifact()
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
    return {"status": "ok", "model": art["model_name"], "trained_at": art["trained_at"]}


@app.post("/predict")
def predict(patient: Patient):
    try:
        return predict_one(patient.model_dump())
    except FileNotFoundError as e:
        raise HTTPException(503, str(e))
