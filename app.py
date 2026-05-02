import streamlit as st
import numpy as np
import pandas as pd
import joblib
import os

# ---------------------------
# PAGE CONFIG
# ---------------------------
st.set_page_config(
    page_title="Neon Student AI",
    page_icon="⚡",
    layout="centered"
)

# ---------------------------
# LOAD MODEL SAFELY
# ---------------------------
MODEL_PATH = "models/student_model.pkl"

if not os.path.exists(MODEL_PATH):
    st.error("❌ Model not found! Run main.py first to generate and train model.")
    st.stop()

model = joblib.load(MODEL_PATH)

# ---------------------------
# LOAD DATA (for smart defaults)
# ---------------------------
DATA_PATH = "outputs/student_data.csv"

if os.path.exists(DATA_PATH):
    df = pd.read_csv(DATA_PATH)
else:
    df = None

# ---------------------------
# NEON UI DESIGN
# ---------------------------
st.markdown("""
<style>

body {
    background-color: #0e0e10;
}

h1 {
    color: #00ffe5;
    text-align: center;
    text-shadow: 0px 0px 20px #00ffe5;
}

h3 {
    color: #ff00ff;
    text-align: center;
    text-shadow: 0px 0px 15px #ff00ff;
}

.stButton>button {
    background: linear-gradient(90deg, #00ffe5, #ff00ff);
    color: black;
    font-weight: bold;
    border-radius: 10px;
    box-shadow: 0px 0px 15px #00ffe5;
}

.block-container {
    padding-top: 2rem;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------
# TITLE
# ---------------------------
st.markdown("<h1>⚡ Student Performance AI</h1>", unsafe_allow_html=True)
st.markdown("<h3>Neon Futuristic Prediction System</h3>", unsafe_allow_html=True)

st.write("")

# ---------------------------
# DATA PREVIEW (OPTIONAL BUT PROFESSIONAL)
# ---------------------------
if df is not None:
    with st.expander("📊 View Sample Dataset"):
        st.dataframe(df.head(10))

# ---------------------------
# DEFAULT VALUES (SMART OR FALLBACK)
# ---------------------------
if df is not None:
    default_attendance = int(df["attendance"].mean())
    default_study = int(df["study_hours"].mean())
    default_assignment = int(df["assignment_score"].mean())
    default_quiz = int(df["quiz_score"].mean())
    default_gpa = float(df["previous_gpa"].mean())
else:
    default_attendance = 75
    default_study = 4
    default_assignment = 70
    default_quiz = 65
    default_gpa = 3.0

# ---------------------------
# INPUT UI
# ---------------------------
st.subheader("🎯 Enter Student Details")

attendance = st.slider("Attendance (%)", 0, 100, default_attendance)
study_hours = st.slider("Study Hours per Week", 0, 10, default_study)
assignment_score = st.slider("Assignment Score", 0, 100, default_assignment)
quiz_score = st.slider("Quiz Score", 0, 100, default_quiz)
previous_gpa = st.slider("Previous GPA", 0.0, 4.0, default_gpa)

internet_access = st.selectbox("Internet Access", ["Yes", "No"])
gender = st.selectbox("Gender", ["Male", "Female"])

# ---------------------------
# ENCODING
# ---------------------------
internet = 1 if internet_access == "Yes" else 0
gen = 1 if gender == "Male" else 0

# ---------------------------
# PREDICTION
# ---------------------------
if st.button("⚡ Predict Performance"):

    input_data = np.array([[attendance, study_hours, assignment_score,
                            quiz_score, previous_gpa,
                            internet, gen]])

    prediction = model.predict(input_data)[0]

    st.write("")

    if prediction == 1:
        st.markdown("""
        <h2 style='color:#00ff88;text-align:center;text-shadow:0px 0px 20px #00ff88;'>
        ✅ PASS - Good Performance
        </h2>
        """, unsafe_allow_html=True)
    else:
        st.markdown("""
        <h2 style='color:#ff0033;text-align:center;text-shadow:0px 0px 20px #ff0033;'>
        ❌ RISK - Needs Improvement
        </h2>
        """, unsafe_allow_html=True)

    st.success("Prediction Completed Successfully ⚡")