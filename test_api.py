from fastapi.testclient import TestClient
from ml_api import app
from secure_api import app as secure_app
client = TestClient(app)
secure_client = TestClient(secure_app)
patient = {
    "mean_radius": 14.5,
    "mean_texture": 20.3,
    "mean_perimeter": 92.0,
    "mean_area": 650.0,
    "mean_smoothness": 0.1}

def test_root():
    response = client.get("/")
    assert response.status_code == 200
def test_health():
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json()["model_loaded"] == True
def test_predict():
    response = client.post("/predict", json=patient)
    assert response.status_code == 200
def test_invalid_data():
    response = client.post("/predict", json={"mean_radius": -5})
    assert response.status_code == 422
def test_batch():
    response = client.post(
        "/predict/batch",
        json={"patients": [patient, patient]})
    assert response.status_code == 200
    assert response.json()["count"] == 2
def test_model_info():
    response = client.get("/model/info")
    assert response.status_code == 200
def test_no_key():
    response = secure_client.post("/predict", json=patient)
    assert response.status_code == 401
def test_correct_key():
    response = secure_client.post(
        "/predict",
        json=patient,
        headers={"X-API-Key": "test123"})
    assert response.status_code == 200
