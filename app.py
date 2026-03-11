import streamlit as st
import pickle
import re
import nltk
import pandas as pd
import matplotlib.pyplot as plt
from wordcloud import WordCloud
from nltk.corpus import stopwords
import gdown
import os

# -----------------------------
# GOOGLE DRIVE FILE IDS
# -----------------------------
model_id = "17RPu3vC-h45C530AtwRh3MfOs1of00hz"
vectorizer_id = "19Sdx8A9ilDo4gUBG3PU66H_XHN8uXYMa"

model_path = "sentiment_model.pkl"
vectorizer_path = "vectorizer.pkl"

# Download model if not present
if not os.path.exists(model_path):
    gdown.download(f"https://drive.google.com/uc?id={model_id}", model_path, quiet=False)

# Download vectorizer if not present
if not os.path.exists(vectorizer_path):
    gdown.download(f"https://drive.google.com/uc?id={vectorizer_id}", vectorizer_path, quiet=False)

# -----------------------------
# DOWNLOAD STOPWORDS
# -----------------------------
nltk.download('stopwords')
stop_words = set(stopwords.words('english'))

# -----------------------------
# TEXT CLEANING FUNCTION
# -----------------------------
def clean_text(text):

    text = text.lower()
    text = re.sub(r"http\S+", "", text)
    text = re.sub(r"@\w+", "", text)
    text = re.sub(r"#\w+", "", text)
    text = re.sub(r"[^a-zA-Z]", " ", text)

    words = text.split()
    words = [word for word in words if word not in stop_words]

    return " ".join(words)

# -----------------------------
# LOAD MODEL
# -----------------------------
model = pickle.load(open(model_path, "rb"))
vectorizer = pickle.load(open(vectorizer_path, "rb"))

# -----------------------------
# STREAMLIT UI
# -----------------------------
st.title("🐦 Twitter Trend Sentiment Analysis System")
st.markdown("### Analyze the sentiment of tweets using Machine Learning")

st.divider()

tweet = st.text_area("✍️ Enter Tweet")

# -----------------------------
# PREDICTION
# -----------------------------
if st.button("Analyze Sentiment"):

    cleaned = clean_text(tweet)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    prob = model.predict_proba(vector)[0]

    confidence = max(prob)

    if prediction == 1:
        st.success("Sentiment: Positive 😀")
    else:
        st.error("Sentiment: Negative 😡")

    st.write("Confidence:", round(confidence * 100, 2), "%")

    st.divider()

    # Bar Chart
    st.subheader("📊 Sentiment Probability")

    data = {
        "Sentiment": ["Negative", "Positive"],
        "Probability": prob
    }

    chart_data = pd.DataFrame(data)

    st.bar_chart(chart_data.set_index("Sentiment"))

    st.divider()

    # Word Cloud
    st.subheader("☁️ Tweet Word Cloud")

    wordcloud = WordCloud(
        width=800,
        height=400,
        background_color='white'
    ).generate(tweet)

    fig, ax = plt.subplots()

    ax.imshow(wordcloud)
    ax.axis("off")

    st.pyplot(fig)