from fastapi import FastAPI
import joblib
import pandas as pd
from pydantic import BaseModel

app = FastAPI()

model = joblib.load("insurance_model.pkl")
class InsuranceInput(BaseModel):
    age: int
    bmi: float
    smoker: int  # 1 for Yes, 0 for No
    
@app.get("/")
def home():
    return {"message": "Insurance Premium Prediction API is running!"}

@app.post("/predict")
def predict_premium(input_data: InsuranceInput):
    
    features=[[input_data.age, input_data.bmi, input_data.smoker]]
    
    prediction = model.predict(features)
    return {"predicted_premium": prediction[0]}   
