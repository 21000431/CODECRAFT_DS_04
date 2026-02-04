# sentiment_analysis.py
import pandas as pd
import re
import matplotlib.pyplot as plt
import seaborn as sns
from textblob import TextBlob
from wordcloud import WordCloud
import os

# Ensure output folder exists
os.makedirs("outputs", exist_ok=True)

# 1️⃣ Load Dataset
df = pd.read_csv("twitter_training.csv")
print("Dataset loaded. Shape:", df.shape)
print(df.head())

# 2️⃣ Clean Text
def clean_text(text):
    if pd.isna(text):
        return ""
    text = text.lower()
    text = re.sub(r"http\S+", "", text)  # remove URLs
    text = re.sub(r"[^a-zA-Z\s]", "", text)  # remove punctuation/numbers
    text = re.sub(r"\s+", " ", text).strip()  # remove extra spaces
    return text

df["clean_text"] = df["text"].apply(clean_text)

# 3️⃣ Compute Sentiment Scores
def get_sentiment(text):
    return TextBlob(text).sentiment.polarity

df["sentiment_score"] = df["clean_text"].apply(get_sentiment)

# 4️⃣ Basic Statistics
print("Sentiment score stats:")
print(df["sentiment_score"].describe())

# 5️⃣ Visualizations

# Distribution of sentiment
plt.figure(figsize=(8,6))
sns.histplot(df["sentiment_score"], bins=30, kde=True, color="skyblue")
plt.title("Sentiment Score Distribution")
plt.xlabel("Sentiment Polarity")
plt.ylabel("Count")
plt.savefig("outputs/sentiment_distribution.png")
plt.show()

# Word Cloud
text_all = " ".join(df["clean_text"])
wordcloud = WordCloud(width=800, height=400, background_color="white").generate(text_all)

plt.figure(figsize=(12,6))
plt.imshow(wordcloud, interpolation="bilinear")
plt.axis("off")
plt.title("Word Cloud of Social Media Text")
plt.savefig("outputs/wordcloud.png")
plt.show()

# Optional: Top 20 frequent words
from collections import Counter
all_words = text_all.split()
top_words = Counter(all_words).most_common(20)
print("Top 20 words:", top_words)

# 6️⃣ Save processed dataset
df.to_csv("outputs/processed_social_data.csv", index=False)
print("Processed data saved to outputs/processed_social_data.csv")
