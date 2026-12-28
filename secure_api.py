from fastapi import FastAPI, HTTPException, Depends
from fastapi.security import APIKeyHeader
import os
import secrets
from ml_api import PatientData, make_prediction
app = FastAPI(title="Secure API")

API_KEY = os.getenv("ML_API_KEY", "test123")
api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False)

def check_api_key(key: str = Depends(api_key_header)):
    if key is None or not secrets.compare_digest(key, API_KEY):
        raise HTTPException(
            status_code=401,
            detail="Brak lub niepoprawny klucz API")
    return key

@app.post("/predict")
def predict(
    data: PatientData,
    key: str = Depends(check_api_key)):
    return make_prediction(data)
