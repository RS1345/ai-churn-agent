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
email = st.text_input("Customer Email")   # NEW

age = st.number_input("Age", min_value=0, value=30)
tenure = st.number_input("Tenure (months)", min_value=0, value=12)
login = st.number_input("Avg login/week", min_value=0, value=3)
trades = st.number_input("Monthly trades", min_value=0, value=5)
portfolio_value = st.number_input("Portfolio Value", min_value=0, value=100000)
portfolio_change = st.number_input("Portfolio Change (%)", value=0)
complaints = st.number_input("Complaints", min_value=0, value=0)
sentiment = st.selectbox("Negative Sentiment", [0, 1])

# SESSION STORAGE (important for send button)
if "message" not in st.session_state:
    st.session_state.message = ""
if "risk" not in st.session_state:
    st.session_state.risk = ""
if "prob" not in st.session_state:
    st.session_state.prob = 0
if "reason" not in st.session_state:
    st.session_state.reason = ""

# ANALYZE BUTTON
if st.button("🔍 Analyze"):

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

    # REASONS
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

    reason_text = ", ".join(reasons) if reasons else "stable engagement"

    # MESSAGE GENERATION
    if risk == "CRITICAL":
        message = f"""Hi {name},

We noticed {reason_text}. Your experience needs immediate attention.

We will:
• Assign a dedicated manager  
• Review your portfolio  
• Resolve all issues  

Please connect with us immediately.

Kotak Securities Team"""

    elif risk == "HIGH":
        message = f"""Hi {name},

We observed {reason_text}.

We’d like to:
• Review your portfolio  
• Share strategies  
• Improve your outcomes  

Let’s connect soon.

Kotak Securities Team"""

    elif risk == "MODERATE":
        message = f"""Hi {name},

We noticed {reason_text}.

We will:
• Share insights  
• Suggest opportunities  
• Improve engagement  

Stay connected.

Kotak Securities Team"""

    else:
        message = f"""Hi {name},

Great to see your engagement.

We’ll continue to support your investment journey.

Kotak Securities Team"""

    # SAVE TO SESSION
    st.session_state.message = message
    st.session_state.risk = risk
    st.session_state.prob = prob
    st.session_state.reason = reason_text

# DISPLAY RESULTS
if st.session_state.message:

    st.write("### 📊 Result")
    st.write("Churn Probability:", round(st.session_state.prob, 2))
    st.write("Risk Level:", st.session_state.risk)

    st.write("### 🧠 Why at Risk")
    st.write(st.session_state.reason)

    st.write("### 📩 Message Preview")
    st.text(st.session_state.message)

    # SEND BUTTON (DEMO)
    if st.button("📤 Send Message"):

        if email == "":
            st.warning("⚠️ Please enter customer email")
        else:
            st.success(f"✅ Message successfully sent to {email}")

      
