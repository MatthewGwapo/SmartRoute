from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from src.predict import SmartRoutePredictor

# 1. Initialize the FastAPI application
app = FastAPI(title="SmartRoute ML API", version="1.0")

# 2. Initialize our machine learning predictor
# This automatically loads the trained models from the /models folder
try:
    predictor = SmartRoutePredictor()
except Exception as e:
    print(f"Error loading model artifacts: {e}")
    predictor = None

# 3. Define what the incoming data should look like (The Blueprint)
class TicketPayload(BaseModel):
    priority: str
    category: str
    customer_tier: str
    body_length_chars: int
    hour_of_day: int
    day_of_week: int

# 4. Create a basic "Welcome" endpoint
@app.get("/")
def home():
    return {"message": "Welcome to the SmartRoute Prediction API! The server is running successfully."}

# 5. Create the live prediction endpoint
@app.post("/predict")
def get_prediction(payload: TicketPayload):
    if not predictor:
        raise HTTPException(status_code=500, detail="Model predictor is not initialized.")
    
    try:
        # Convert the incoming data to a normal dictionary
        input_data = payload.model_dump()
        
        # Run it through your existing prediction code
        result = predictor.predict(input_data)
        
        # Return the results as a clean JSON response
        return {
            "predicted_resolution_time_mins": result.predicted_resolution_time_mins,
            "sla_breach_probability": result.sla_breach_probability,
            "sla_breach_prediction": result.sla_breach_prediction
        }
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))