from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Any
import joblib
import pandas as pd

from src.config import BEST_MODEL_PATH

app = FastAPI(title="Housing Price Prediction API")

model = joblib.load(BEST_MODEL_PATH)

class PredictionRequest(BaseModel):
    features: dict[str, Any]

@app.get("/")
def home():
    return {"message": "Housing Price Prediction API is running"}

@app.post("/predict")
def predict(request: PredictionRequest):
    try:
        input_df = pd.DataFrame([request.features])

        expected_columns = list(model.feature_names_in_)
        input_df = input_df.reindex(columns=expected_columns)

        prediction = model.predict(input_df)

        return {
            "predicted_sale_price": float(prediction[0])
        }

    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))