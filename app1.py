from fastapi import FastAPI
import pickle
import pandas as pd

app = FastAPI()  # 👈 this must be here

# Load model and vectorizer
with open("model.pkl", "rb") as f:
    model = pickle.load(f)

with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

@app.get("/")
def home():
    return {"message": "Customer Feedback Sentiment API is working!"}

@app.post("/predict")
def predict_sentiment(text: str):
    text_vec = vectorizer.transform([text])
    prediction = model.predict(text_vec)[0]
    sentiment = "Positive" if prediction == 1 else "Negative"
    return {"sentiment": sentiment}
