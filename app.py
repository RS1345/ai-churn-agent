import streamlit as st
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

# TITLE
st.title("🤖 AI Retention Agent")

# LOAD DATA
@st.cache_data
def load_model():
    df = pd.read_csv("churn_data.csv")
    X = df.drop(["customer_id", "churn"], axis=1)
    y = df["churn"]

    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X, y)

    return model, X.columns

model, columns = load_model()

# INPUTS
name = st.text_input("Customer Name")

age = st.number_input("Age", 18, 100, 30)
tenure = st.number_input("Tenure (months)", 1, 60, 12)
login = st.number_input("Avg login/week", 0, 10, 3)
trades = st.number_input("Monthly trades", 0, 50, 5)
portfolio_value = st.number_input("Portfolio Value", 0, 10000000, 100000)
portfolio_change = st.number_input("Portfolio Change (%)", -100, 100, 0)
complaints = st.number_input("Complaints", 0, 10, 0)
sentiment = st.selectbox("Negative Sentiment", [0, 1])

# BUTTON
if st.button("Analyze"):

    new_customer = pd.DataFrame([[
        age, tenure, login, trades,
        portfolio_value, portfolio_change,
        complaints, sentiment
    ]], columns=columns)

    prob = model.predict_proba(new_customer)[0][1]

    # RISK
    if prob >= 0.75:
        risk = "CRITICAL"
    elif prob >= 0.55:
        risk = "HIGH"
    elif prob >= 0.35:
        risk = "MODERATE"
    else:
        risk = "LOW"

    # MESSAGE
    if risk == "CRITICAL":
        message = f"Hi {name}, we will immediately contact you and resolve your issues."
    elif risk == "HIGH":
        message = f"Hi {name}, we’d like to review your portfolio and guide you."
    elif risk == "MODERATE":
        message = f"Hi {name}, we’ll share insights to improve your engagement."
    else:
        message = f"Hi {name}, great to see your engagement. Keep investing!"

    # OUTPUT
    st.write("### Result")
    st.write("Probability:", round(prob,2))
    st.write("Risk:", risk)
    st.write("Message:", message)
