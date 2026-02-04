# Social Media Sentiment Analyzer

## Overview
Real-time sentiment analysis web app using FastAPI and TextBlob. Users can input social media text to see sentiment polarity and label.

## Features
- Clean and preprocess input text
- Compute sentiment score and label (Positive, Neutral, Negative)
- Live prediction via web interface

## Tech Stack
- Python, FastAPI, TextBlob
- HTML, JavaScript (frontend)
- Matplotlib / WordCloud (optional for visualizations)

## How to Run
1. Install dependencies:
```bash
pip install -r requirements.txt
python -m textblob.download_corpora
