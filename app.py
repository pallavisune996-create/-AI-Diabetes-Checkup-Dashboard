import streamlit as st
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

# --- PAGE CONFIG ---
st.set_page_config(page_title="Diabetes Checkup", layout="wide")

# --- CUSTOM CSS FOR PERFECT GREY THEME ---
st.markdown("""
    <style>
    /* Perfect Grey Gradient Background */
    .stApp {
        background: linear-gradient(135deg, #e0e0e0 0%, #bdc3c7 100%);
        background-attachment: fixed;
    }

    /* Glassmorphism Main Container */
    .main-container {
        background: rgba(255, 255, 255, 0.7);
        border-radius: 20px;
        padding: 40px;
        backdrop-filter: blur(10px);
        border: 1px solid rgba(255, 255, 255, 0.3);
        box-shadow: 0 8px 32px 0 rgba(0, 0, 0, 0.1);
        margin: 10px;
    }

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {
        background-color: rgba(255, 255, 255, 0.4) !important;
    }

    /* Result Result Cards */
    .result-card {
        padding: 25px;
        border-radius: 15px;
        text-align: center;
        font-size: 22px;
        font-weight: 700;
        margin-top: 20px;
        border: 2px solid;
    }
    .healthy {
        background-color: #d1e7dd;
        color: #0f5132;
        border-color: #badbcc;
    }
    .unhealthy {
        background-color: #f8d7da;
        color: #842029;
        border-color: #f5c2c7;
    }
    </style>
    """, unsafe_allow_html=True)

# --- DATA & MODEL (Optimized with Caching) ---
@st.cache_data
def get_processed_data():
    df = pd.read_csv("diabetes.csv")
    x = df.drop(["Outcome"], axis=1)
    y = df.iloc[:, -1]
    x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=0)
    
    rf = RandomForestClassifier(random_state=0)
    rf.fit(x_train, y_train)
    acc = accuracy_score(y_test, rf.predict(x_test))
    return rf, acc, df

rf_model, accuracy, raw_df = get_processed_data()

# --- SIDEBAR INPUTS ---
st.sidebar.header("📊 Patient Inputs")

def get_user_inputs():
    # Organized sliders with correct steps
    p = st.sidebar.slider("Pregnancies", 0, 17, 3)
    g = st.sidebar.slider("Glucose", 0, 200, 120)
    bp = st.sidebar.slider("Blood Pressure", 0, 122, 70)
    stk = st.sidebar.slider("Skin Thickness", 0, 100, 20)
    ins = st.sidebar.slider("Insulin", 0, 846, 79)
    bmi = st.sidebar.slider("BMI", 0.0, 67.0, 25.0)
    dpf = st.sidebar.slider("Pedigree Function", 0.0, 2.5, 0.47, 0.01)
    age = st.sidebar.slider("Age", 21, 88, 33)

    return pd.DataFrame({
        "Pregnancies": [p], "Glucose": [g], "BloodPressure": [bp],
        "SkinThickness": [stk], "Insulin": [ins], "BMI": [bmi],
        "DiabetesPedigreeFunction": [dpf], "Age": [age]
    })

user_df = get_user_inputs()

# --- MAIN DASHBOARD ---
st.markdown('<div class="main-container">', unsafe_allow_html=True)

st.title("🩺 Diabetes Checkup Dashboard")
st.caption("2026 AI-Powered Diagnostic Assistant")

col1, col2 = st.columns([1, 1.2])

with col1:
    st.subheader("Current Parameters")
    # Clean table for user data
    st.dataframe(user_df.T.rename(columns={0: "Value"}), use_container_width=True)

with col2:
    st.subheader("Diagnosis Results")
    st.metric(label="Model Confidence (Accuracy)", value=f"{accuracy*100:.2f}%")
    
    # Prediction logic
    prediction = rf_model.predict(user_df)
    
    if prediction[0] == 0:
        st.markdown('<div class="result-card healthy">✅ You are Healthy</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="result-card unhealthy">⚠️ High Risk of Diabetes</div>', unsafe_allow_html=True)

# Data Explorer Section
st.markdown("---")
with st.expander("🔍 View Clinical Training Data Details"):
    tab1, tab2 = st.tabs(["Statistics", "Visualization"])
    with tab1:
        st.write(raw_df.describe())
    with tab2:
        st.bar_chart(raw_df[['Glucose', 'BMI', 'Age']].head(50))

st.markdown('</div>', unsafe_allow_html=True)
