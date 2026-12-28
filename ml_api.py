from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import joblib
import json
import numpy as np
app = FastAPI(title="Breast Cancer API", version="1.0.0")

try:
    model = joblib.load("models/best_model.pkl")
    with open("models/metadata.json") as f:
        metadata = json.load(f)
except Exception:
    model = None
    metadata = None

class PatientData(BaseModel):
    mean_radius: float = Field(ge=0)
    mean_texture: float = Field(ge=0)
    mean_perimeter: float = Field(ge=0)
    mean_area: float = Field(ge=0)
    mean_smoothness: float = Field(ge=0, le=1)
class BatchData(BaseModel):
    patients: list[PatientData] = Field(min_length=1)
@app.get("/")
def root():
    return {"message": "Breast Cancer API"}

@app.get("/health")
def health():
    return {
        "status": "healthy" if model is not None else "error",
        "model_loaded": model is not None}

@app.get("/model/info")
def model_info():
    if metadata is None:
        raise HTTPException(503, "Brak metadanych")
    return metadata
def make_prediction(data):
    if model is None:
        raise HTTPException(503, "Brak modelu")
    features = np.array([[
        data.mean_radius,
        data.mean_texture,
        data.mean_perimeter,
        data.mean_area,
        data.mean_smoothness]])
    try:
        prediction = int(model.predict(features)[0])
        probability = float(model.predict_proba(features).max())
    except Exception:
        raise HTTPException(500, "Błąd predykcji")
    return {
        "prediction": prediction,
        "label": "benign" if prediction == 1 else "malignant",
        "probability": round(probability, 4)}

@app.post("/predict")
def predict(data: PatientData):
    return make_prediction(data)
@app.post("/predict/batch")
def predict_batch(batch: BatchData):
    results = []
    for patient in batch.patients:
        results.append(make_prediction(patient))
    return {
        "predictions": results,
        "count": len(results)}
