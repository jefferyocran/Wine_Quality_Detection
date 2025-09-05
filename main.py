# REST API with FastAPI (api.py)
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import joblib
import pandas as pd

model = joblib.load('wine_quality_model.pkl')

class WineFeatures(BaseModel):
    fixed_acidity: float
    volatile_acidity: float
    citric_acid: float
    residual_sugar: float
    chlorides: float
    free_sulfur_dioxide: float
    total_sulfur_dioxide: float
    density: float
    pH: float
    sulphates: float
    alcohol: float

app = FastAPI(title="Wine Quality Predictor")

@app.get('/')
def read_root():
    return {"message": "Wine Quality Prediction API"}

@app.post('/predict')
def predict_quality(wine: WineFeatures):
    try:
        features = pd.DataFrame([wine.dict()])
        features.columns = [col.replace('_', ' ') for col in features.columns]
        prediction = model.predict(features)
        return {"predicted_quality": int(prediction[0])}
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.get('/health')
def health_check():
    return {"status": "healthy"}