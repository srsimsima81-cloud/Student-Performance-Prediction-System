# ⚡ Student Performance Prediction System

## 📌 Project Overview
The Student Performance Prediction System is a machine learning project that predicts whether a student will pass or fail based on academic and behavioral features such as attendance, study hours, quiz scores, assignment marks, previous GPA, and engagement indicators. The system uses synthetic data generation to simulate a real-world education analytics pipeline.

## 🎯 Objective
- Predict student academic performance (Pass/Fail)
- Identify at-risk students early
- Build an end-to-end ML pipeline
- Demonstrate model deployment using Streamlit and FastAPI
- Create a portfolio-ready project for placements

## 📁 Project Structure
Student-Performance-Prediction/
│
├── main.py                  # ML pipeline (data generation, preprocessing, training, evaluation)
├── app.py                   # Streamlit neon UI
├── api.py                   # FastAPI inference service (optional)
├── requirements.txt
├── .gitignore
├── README.md
│
├── data/
│   └── student_data.csv     # auto-generated dataset
│
├── models/
│   └── student_model.pkl    # trained ML model
│
├── outputs/
│   ├── report.txt           # evaluation report
│   └── student_data.csv     # exported dataset
│
├── images/
│   ├── class_distribution.png
│   ├── study_vs_assignment.png
│   ├── correlation_heatmap.png
│   └── confusion_matrix.png

## ⚙️ Project Flow
DATA GENERATION → FEATURE ENGINEERING → PREPROCESSING → MODEL TRAINING → EVALUATION → MODEL SAVING → OUTPUT GENERATION → STREAMLIT UI → FASTAPI (OPTIONAL)

## 🚀 How to Run

Install dependencies:
pip install -r requirements.txt

Run ML pipeline:
python main.py

Run Streamlit UI:
streamlit run app.py

Run FastAPI (optional):
uvicorn api:app --reload

## 📊 Outputs Generated Automatically
- Synthetic student dataset (CSV)
- Trained ML model (.pkl)
- Classification report (TXT)
- Confusion matrix image
- Correlation heatmap
- Feature distribution plots

## 🧠 Model Workflow
Input Features:
- Attendance
- Study Hours
- Quiz Score
- Assignment Score
- Previous GPA
- Internet Access
- Gender

↓
Data Preprocessing
↓
Random Forest Classifier
↓
Prediction Output (PASS / FAIL)

## 🎨 Streamlit UI Features
- Neon futuristic dark theme
- Interactive sliders for input
- Real-time prediction system
- Dataset preview section
- Clean ML dashboard interface

## 🧪 Sample Prediction
Input:
Attendance: 85
Study Hours: 6
Quiz Score: 78
Assignment Score: 80
GPA: 3.2

Output:
PASS (High Performance)

## 📌 Use Cases
- Student performance tracking
- Academic risk identification
- EdTech personalization systems
- Dropout prevention systems
- Institutional analytics dashboards

## 🔮 Future Improvements
- XGBoost / LightGBM integration
- SHAP explainability (why prediction happened)
- Real-time database integration
- Next.js admin dashboard
- Email alert system for at-risk students
- Cloud deployment (AWS / Render)

## 🧑‍💻 Project Summary
This project demonstrates an end-to-end machine learning system including data generation, model training, evaluation, deployment, and UI development. It is designed as a portfolio-ready project for Data Science and Machine Learning roles.