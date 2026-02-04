from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from textblob import TextBlob
import pickle

app = FastAPI(title="Social Media Sentiment API")

# Allow CORS from any origin (so frontend can call API)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Input data model
class TextInput(BaseModel):
    text: str

# Optional: Wrap preprocessing + sentiment
def get_sentiment(text: str) -> float:
    text_clean = text.lower()
    text_clean = ''.join(c for c in text_clean if c.isalpha() or c.isspace())
    return TextBlob(text_clean).sentiment.polarity

@app.get("/")
async def root():
    return {"message": "Sentiment Analysis API is running"}

@app.post("/predict")
async def predict_sentiment(input: TextInput):
    score = get_sentiment(input.text)
    label = "Positive" if score > 0 else "Negative" if score < 0 else "Neutral"
    return {"sentiment_score": score, "sentiment_label": label}
