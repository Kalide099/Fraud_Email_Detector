# streamlit_app.py
import streamlit as st
import joblib
from sklearn.naive_bayes import MultinomialNB

model = joblib.load("model.pkl")  # Save your trained model first
vectorizer = joblib.load("vectorizer.pkl")

st.title("Email Fraud Detector")
email_text = st.text_area("Paste email content:")

if st.button("Detect"):
    vec = vectorizer.transform([email_text])
    prediction = model.predict(vec)
    st.write("Prediction:", prediction[0])
