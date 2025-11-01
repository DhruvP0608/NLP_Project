import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from wordcloud import WordCloud
import joblib
import numpy as np
from pathlib import Path

# -------------------- PAGE CONFIG --------------------
st.set_page_config(page_title="NLP Insights Dashboard", page_icon="🧠", layout="wide")

# -------------------- POLISHED UI STYLE --------------------
st.markdown("""
    <style>
    /* Global Dark Theme */
    .main {
        background-color: #0d1117;
        color: #e6edf3;
    }
    h1, h2, h3, h4 {
        color: #f0f6fc;
        font-family: 'Inter', sans-serif;
        font-weight: 700;
        margin: 0;
    }
    p, label, span {
        font-family: 'Inter', sans-serif;
        color: #d0d7de;
        margin: 0;
    }

    /* Title alignment fix */
    .custom-title {
        text-align: center;
        padding: 1.5rem 0 0.8rem 0;
        border-bottom: 2px solid rgba(88, 166, 255, 0.3);
        margin-bottom: 1rem;
        border-radius: 6px;
    }
    .custom-title h1 {
        font-size: 42px;
        margin-bottom: 6px;
        line-height: 1.1;
    }
    .custom-title p {
        font-size: 16px;
        color: #9ea7b3;
    }

    /* Buttons */
    div.stButton > button {
        background: linear-gradient(90deg, #58a6ff, #1f6feb);
        color: white;
        border: none;
        border-radius: 10px;
        padding: 0.6rem 1.2rem;
        font-size: 15px;
        font-weight: 600;
        transition: all 0.25s ease;
    }
    div.stButton > button:hover {
        transform: translateY(-3px);
        box-shadow: 0px 6px 20px rgba(31, 111, 235, 0.25);
    }

    /* Inputs */
    textarea, input {
        background-color: #0f1720 !important;
        color: #e6edf3 !important;
        border: 1px solid #26313a !important;
        border-radius: 10px !important;
    }

    /* Data containers */
    .stDataFrame, .stPlotlyChart, .stImage {
        border-radius: 12px;
        background-color: #0f1720;
        padding: 12px;
        box-shadow: 0 4px 10px rgba(0,0,0,0.25);
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background-color: #0c1317;
    }

    /* Center layout fix: remove top clipping */
    .block-container {
        padding-top: 2.5rem !important;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------- PATH CONFIG --------------------
BASE = Path(r"C:\Users\dhruv\OneDrive\Desktop\Internshala Records\Projects\Course 7\Final Submission Dhruv")
A_PATH = BASE / "Part A" / "imdb_preprocessed.csv"
B_PATH = BASE / "Part B" / "news_preprocessed.csv"
SENT_MODEL = BASE / "Part A" / "sentiment_model.joblib"
SENT_VECT = BASE / "Part A" / "tfidf_vectorizer.joblib"
NEWS_MODEL = BASE / "Part B" / "news_category_model.joblib"
NEWS_VECT = BASE / "Part B" / "news_tfidf_vectorizer.joblib"
NEWS_LE = BASE / "Part B" / "news_label_encoder.joblib"

# -------------------- UTILITIES --------------------
def safe_join_text(series):
    return " ".join([str(x) for x in series if isinstance(x, str) and x.strip()])

def make_wordcloud(text, colormap="viridis", width=600, height=400):
    if not isinstance(text, str): text = str(text)
    text = text.strip()
    if not text: return None
    return WordCloud(width=width, height=height, background_color='white', colormap=colormap).generate(text)

@st.cache_resource
def load_model(path):
    try:
        return joblib.load(path)
    except Exception as e:
        st.error(f"Failed to load {path.name}: {e}")
        return None

@st.cache_data
def load_csv(path):
    try:
        return pd.read_csv(path)
    except Exception as e:
        st.error(f"Failed to load CSV: {e}")
        return pd.DataFrame()

# -------------------- SIDEBAR --------------------
st.sidebar.title("NLP Insights Portal")
page = st.sidebar.radio("Navigate", ["Part A: IMDb Sentiment", "Part B: News Classification"])

# -------------------- PART A --------------------
if page == "Part A: IMDb Sentiment":
    st.markdown("""
        <div class="custom-title">
            <h1>IMDb Movie Review Sentiment Analysis</h1>
            <p>Exploring sentiment patterns and model performance</p>
        </div>
    """, unsafe_allow_html=True)

    df_a = load_csv(A_PATH)
    if df_a.empty:
        st.warning("IMDb preprocessed dataset not found or empty.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Sentiment Distribution")
            fig, ax = plt.subplots(figsize=(6,4))
            sns.countplot(data=df_a, x='sentiment', hue='sentiment', palette='coolwarm', legend=False, ax=ax)
            ax.set_title("Class Balance")
            st.pyplot(fig)
        with col2:
            st.subheader("Review Length Distribution")
            fig, ax = plt.subplots(figsize=(6,4))
            sns.histplot(df_a['word_count'].dropna(), bins=50, kde=True, color="#58a6ff", ax=ax)
            ax.set_title("Word Count Distribution")
            st.pyplot(fig)

        # Word Clouds
        st.subheader("Word Clouds by Sentiment")
        pos_text = safe_join_text(df_a.loc[df_a['sentiment']=='positive', 'cleaned_text'])
        neg_text = safe_join_text(df_a.loc[df_a['sentiment']=='negative', 'cleaned_text'])
        wc_pos = make_wordcloud(pos_text, colormap='Greens')
        wc_neg = make_wordcloud(neg_text, colormap='Reds')

        c3, c4 = st.columns(2)
        with c3:
            if wc_pos:
                st.image(wc_pos.to_array(), caption="Positive Reviews", use_container_width=True)
        with c4:
            if wc_neg:
                st.image(wc_neg.to_array(), caption="Negative Reviews", use_container_width=True)

        st.subheader("Model Performance Overview")
        metrics_a = pd.DataFrame({
            "Model": ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest"],
            "Accuracy": [0.88, 0.85, 0.89, 0.83],
            "F1 Score": [0.88, 0.84, 0.89, 0.82]
        })
        st.dataframe(metrics_a, use_container_width=True)

        st.markdown("### Try it Yourself")
        model_a = load_model(SENT_MODEL)
        tfidf_a = load_model(SENT_VECT)
        user_input = st.text_area("Enter a movie review to analyze:", height=140)
        if st.button("Analyze Sentiment"):
            if user_input.strip():
                vec = tfidf_a.transform([user_input])
                pred = model_a.predict(vec)[0]
                sentiment = "Positive" if int(pred) == 1 else "Negative"
                st.success(f"Predicted Sentiment: **{sentiment}**")
            else:
                st.warning("Please enter a review.")

# -------------------- PART B --------------------
elif page == "Part B: News Classification":
    st.markdown("""
        <div class="custom-title">
            <h1>News Article Classification</h1>
            <p>Categorizing news articles using text-based machine learning</p>
        </div>
    """, unsafe_allow_html=True)

    df_b = load_csv(B_PATH)
    if df_b.empty:
        st.warning("News preprocessed dataset not found or empty.")
    else:
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Category Distribution")
            fig, ax = plt.subplots(figsize=(8,4))
            sns.countplot(data=df_b, x='category', hue='category', palette='Set2', legend=False, ax=ax)
            plt.xticks(rotation=45, ha='right')
            ax.set_xlabel("")
            st.pyplot(fig)
        with col2:
            st.subheader("Average Article Length by Category")
            avg_len = df_b.groupby('category')['word_count'].mean().sort_values()
            fig, ax = plt.subplots(figsize=(6,4))
            sns.barplot(x=avg_len.values, y=avg_len.index, hue=avg_len.index, dodge=False, legend=False, palette='coolwarm', ax=ax)
            ax.set_xlabel("Average Word Count")
            st.pyplot(fig)

        # Word Clouds
        st.subheader("Category Word Clouds")
        cats = list(df_b['category'].dropna().unique())
        if cats:
            cols = st.columns(3)
            for i, cat in enumerate(cats[:6]):
                with cols[i % 3]:
                    text = safe_join_text(df_b.loc[df_b['category']==cat, 'cleaned_text'])
                    wc = make_wordcloud(text, colormap='viridis', width=600, height=350)
                    if wc:
                        st.image(wc.to_array(), caption=cat.title(), use_container_width=True)
                    else:
                        st.info(f"No text for {cat}")
        else:
            st.info("No categories available for word clouds.")

        # Model Performance
        st.subheader("Model Performance Overview")
        metrics_b = pd.DataFrame({
            "Model": ["Logistic Regression", "Naive Bayes", "Linear SVM", "Random Forest"],
            "Accuracy": [0.93, 0.91, 0.94, 0.89],
            "F1 Score": [0.93, 0.90, 0.94, 0.88]
        })
        st.dataframe(metrics_b, use_container_width=True)

        # Prediction
        st.markdown("### Predict Article Category")
        model_b = load_model(NEWS_MODEL)
        tfidf_b = load_model(NEWS_VECT)
        le = load_model(NEWS_LE)
        user_article = st.text_area("Enter a news article:", height=180)
        if st.button("Classify Article"):
            if not user_article.strip():
                st.warning("Please enter article text.")
            elif model_b is None or tfidf_b is None or le is None:
                st.error("Model/vectorizer/label encoder missing.")
            else:
                vec = tfidf_b.transform([user_article])
                try:
                    pred = model_b.predict(vec)[0]
                    try:
                        label = le.inverse_transform([pred])[0]
                    except Exception:
                        label = str(pred)
                    st.success(f"Predicted Category: **{label}**")
                except Exception as e:
                    st.error(f"Prediction failed: {e}")
