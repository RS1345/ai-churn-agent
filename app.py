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

# INPUTS (MORE FLEXIBLE)
name = st.text_input("Customer Name")

age = st.number_input("Age", min_value=0, value=30)
tenure = st.number_input("Tenure (months)", min_value=0, value=12)
login = st.number_input("Avg login/week", min_value=0, value=3)
trades = st.number_input("Monthly trades", min_value=0, value=5)
portfolio_value = st.number_input("Portfolio Value", min_value=0, value=100000)
portfolio_change = st.number_input("Portfolio Change (%)", value=0)
complaints = st.number_input("Complaints", min_value=0, value=0)
sentiment = st.selectbox("Negative Sentiment", [0, 1])

# BUTTON
if st.button("Analyze"):

    new_customer = pd.DataFrame([[
        age, tenure, login, trades,
        portfolio_value, portfolio_change,
        complaints, sentiment
    ]], columns=columns)

    prob = model.predict_proba(new_customer)[0][1]

    # RISK LEVEL
    if prob >= 0.75:
        risk = "CRITICAL"
    elif prob >= 0.55:
        risk = "HIGH"
    elif prob >= 0.35:
        risk = "MODERATE"
    else:
        risk = "LOW"

    # REASONING ENGINE
    reasons = []

    if portfolio_change < -10:
        reasons.append("significant portfolio losses")
    elif portfolio_change < 0:
        reasons.append("declining portfolio performance")

    if complaints >= 2:
        reasons.append("multiple unresolved complaints")
    elif complaints == 1:
        reasons.append("recent customer concern")

    if login <= 1:
        reasons.append("low engagement with the platform")

    if trades <= 2:
        reasons.append("reduced trading activity")

    if sentiment == 1:
        reasons.append("negative interaction sentiment")

    if not reasons:
        reason_text = "stable engagement and satisfactory experience"
    else:
        reason_text = ", ".join(reasons)

    # FULL CUSTOM MESSAGE
    if risk == "CRITICAL":
        message = f"""
Hi {name},

We noticed that your recent experience with our platform may not have met your expectations.

Specifically, we observed {reason_text}. This indicates that you might be facing challenges that require immediate attention.

We want to assure you that your relationship with us is important. To support you better, we will:

• Assign a dedicated relationship manager to address your concerns  
• Provide a detailed portfolio review to help recover performance  
• Prioritize resolution of any outstanding issues  
• Offer personalized advisory support  

We request you to connect with us at your earliest convenience so we can assist you effectively.

Regards,  
Kotak Securities Team
"""

    elif risk == "HIGH":
        message = f"""
Hi {name},

We’ve been reviewing your recent activity and noticed {reason_text}.

We believe there is an opportunity to improve your investment experience and outcomes.

To support you, we would like to:

• Conduct a personalized portfolio review  
• Share tailored investment strategies  
• Help optimize your trading decisions  

Let’s connect soon to ensure you get the best value from our platform.

Regards,  
Kotak Securities Team
"""

    elif risk == "MODERATE":
        message = f"""
Hi {name},

We noticed some changes in your activity, particularly {reason_text}.

We would like to help you stay on track with your investment goals.

Here’s how we can support you:

• Provide curated market insights  
• Suggest relevant investment opportunities  
• Help improve engagement with better tools  

We look forward to supporting your journey.

Regards,  
Kotak Securities Team
"""

    else:
        message = f"""
Hi {name},

Great to see your continued engagement with our platform.

Your activity reflects {reason_text}, which indicates a positive experience.

We will continue to:

• Provide high-quality insights  
• Offer new investment opportunities  
• Support your long-term financial goals  

Thank you for being a valued customer.

Regards,  
Kotak Securities Team
"""

    # OUTPUT
    st.write("### 📊 Result")
    st.write("Churn Probability:", round(prob, 2))
    st.write("Risk Level:", risk)

    st.write("### 🧠 Why at Risk")
    st.write(reason_text)

    st.write("### 📩 Personalized Message")
    st.text(message)
