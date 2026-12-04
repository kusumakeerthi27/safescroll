import sys
sys.path.append("src")

import streamlit as st
import pandas as pd
from predict import analyze

st.set_page_config(page_title="SafeScroll", page_icon="🛡️", layout="centered")

st.title("🛡️ SafeScroll")
st.caption("AI-powered cyberbullying detection with sentiment analysis")

def pretty(label):
    return label.replace("_cyberbullying", "").replace("_", " ").title()

tab1, tab2, tab3 = st.tabs(["Single comment", "Batch (CSV)", "About & Results"])
with tab1:
    text = st.text_area("Paste a comment or post", height=130)
    if st.button("Analyze", type="primary"):
        if not text.strip():
            st.warning("Please enter some text.")
        else:
            label, conf, sent = analyze(text)
            if label == "not_cyberbullying":
                st.success("✅ No bullying detected")
            else:
                st.error(f"⚠️ Possible bullying detected: {pretty(label)}")
            c1, c2 = st.columns(2)
            c1.metric("Confidence", f"{conf:.0%}")
            c2.metric("Sentiment (-1 to +1)", f"{sent:.2f}")
            st.progress(min(max((sent + 1) / 2, 0.0), 1.0))

with tab2:
    st.write("Upload a CSV with a column named **comment**.")
    file = st.file_uploader("CSV file", type="csv")
    if file:
        df = pd.read_csv(file)
        if "comment" not in df.columns:
            st.error("Your CSV needs a 'comment' column.")
        else:
            results = df["comment"].astype(str).apply(analyze)
            df["label"] = [pretty(r[0]) for r in results]
            df["confidence"] = [round(r[1], 3) for r in results]
            df["sentiment"] = [round(r[2], 3) for r in results]
            st.dataframe(df)
            st.bar_chart(df["label"].value_counts())
            st.download_button("Download results", df.to_csv(index=False),
                               "safescroll_results.csv", "text/csv")

with tab3:
    st.markdown("""
    **SafeScroll** classifies text into types of cyberbullying using TF-IDF and
    Logistic Regression, and adds a VADER sentiment score.

    ⚠️ This is a learning project. It can make mistakes, especially with sarcasm,
    slang, and context. It should support human moderators, not replace them.
    """)
    st.subheader("Model performance")
    st.image("reports/confusion_matrix.png", caption="Confusion matrix on the test set")
    st.subheader("Common words by category")
    from pathlib import Path
    for img in sorted(Path("reports/wordclouds").glob("*.png")):
        st.image(str(img), caption=img.stem.replace("_", " ").title())