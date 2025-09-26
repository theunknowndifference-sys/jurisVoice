import streamlit as st
import pandas as pd
from transformers import pipeline
from wordcloud import WordCloud
import matplotlib.pyplot as plt
import plotly.express as px

st.title("PolicySense – AI-powered Feedback Analyzer")

uploaded_file = st.file_uploader("Upload Comments CSV", type="csv")

if uploaded_file:
    df = pd.read_csv(uploaded_file)

    st.subheader("Uploaded Data")
    st.dataframe(df.head())

    # Sentiment
    sentiment = pipeline("sentiment-analysis", model="cardiffnlp/twitter-xlm-roberta-base-sentiment")
    df['sentiment'] = df['comment_text'].apply(lambda x: sentiment(str(x)[:512])[0]['label'])

    # Actionability
    def score_comment(text):
        text = str(text).lower()
        if "should" in text or "recommend" in text:
            return 9
        elif "confusing" in text or "stupid" in text:
            return 2
        else:
            return 5
    df['actionability'] = df['comment_text'].apply(score_comment)

    st.subheader("Processed Results")
    st.dataframe(df.head(10))

    # Word cloud
    st.subheader("Word Cloud")
    text_all = " ".join(df['comment_text'].astype(str).tolist())
    wc = WordCloud(width=800, height=300, background_color="white").generate(text_all)
    plt.imshow(wc, interpolation="bilinear")
    plt.axis("off")
    st.pyplot(plt)

    # Sentiment chart
    st.subheader("Sentiment Distribution")
    fig = px.histogram(df, x="sentiment", title="Sentiment Count")
    st.plotly_chart(fig)

    # Download processed results
    st.download_button("Download Processed CSV", df.to_csv(index=False), "results.csv")
