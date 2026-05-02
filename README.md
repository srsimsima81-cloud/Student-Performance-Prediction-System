# ⚡ Student Performance Prediction System

## 📌 Overview
The Student Performance Prediction System is an end-to-end Machine Learning project designed to predict whether a student will pass or fail based on academic and behavioral factors such as attendance, study hours, quiz scores, assignments, and GPA. This project simulates how schools, colleges, and EdTech companies use predictive analytics to identify at-risk students early and improve academic outcomes.

## 🎯 Objectives
- Predict student end-term performance (Pass / Fail)
- Identify weak students early for intervention
- Demonstrate a complete ML workflow from data to deployment
- Build a portfolio-ready project for placements and internships
- Showcase Data Science, Machine Learning, and Analytics skills

## 🧠 Problem Statement
Educational institutions often struggle to identify students who may underperform until final results are released. This system uses historical and behavioral data to predict outcomes earlier, allowing proactive support strategies.

## 🏗️ Tech Stack
- Python
- Pandas
- NumPy
- Scikit-learn
- Matplotlib
- Seaborn
- Joblib
- Streamlit
- FastAPI
- Git & GitHub

## 📁 Project Structure
```text
Student-Performance-Prediction-System/
│
├── data/                   # Generated / stored datasets
├── images/                 # Charts and visualizations
├── models/                 # Trained ML models
├── notebooks/              # Jupyter notebooks
├── outputs/                # Reports and predictions
├── src/                    # Source code files
│   ├── train.py
│   ├── predict.py
│   └── utils.py
│
├── app.py                  # Streamlit dashboard
├── api.py                  # FastAPI backend
├── main.py                 # Main training pipeline
├── requirements.txt
├── .gitignore
└── README.md
```

## ⚙️ Workflow
```text
Student Data
   ↓
Preprocessing
   ↓
Feature Engineering
   ↓
Train/Test Split
   ↓
Model Training
   ↓
Evaluation
   ↓
Prediction
   ↓
Dashboard / API Deployment
```

## 📊 Features Used
- Attendance Percentage
- Study Hours per Week
- Quiz Scores
- Assignment Scores
- Previous GPA
- Participation Level
- Internet Access
- Gender / Demographics (optional)

## 🤖 Machine Learning Model
The project uses:

- Random Forest Classifier (Primary Model)

Possible future upgrades:

- XGBoost
- LightGBM
- Logistic Regression
- Neural Networks

## 📈 Evaluation Metrics
- Accuracy Score
- Precision
- Recall
- F1 Score
- Confusion Matrix

## 🚀 How to Run

### 1️⃣ Clone Repository
```bash
git clone https://github.com/srsimsima81-cloud/Student-Performance-Prediction-System.git
cd Student-Performance-Prediction-System
```

### 2️⃣ Create Virtual Environment
```bash
python -m venv venv
venv\Scripts\activate
```

### 3️⃣ Install Dependencies
```bash
pip install -r requirements.txt
```

### 4️⃣ Run Training Pipeline
```bash
python main.py
```

### 5️⃣ Run Streamlit Dashboard
```bash
streamlit run app.py
```

### 6️⃣ Run FastAPI Server
```bash
uvicorn api:app --reload
```

## 📊 Generated Outputs
After running the project:

- Synthetic student dataset
- Trained model (`.pkl`)
- Confusion matrix
- Correlation heatmap
- Feature charts
- Prediction reports

## 🎨 Dashboard Highlights
- Futuristic Neon UI
- Real-time student prediction
- Clean analytics layout
- Interactive controls

## 📌 Real-World Use Cases
- College performance monitoring
- Student dropout prevention
- Personalized learning systems
- Academic analytics platforms
- Scholarship eligibility screening

## 🔮 Future Improvements
- SHAP Explainable AI
- Real-time database integration
- Next.js Admin Dashboard
- Cloud Deployment (AWS / Azure / Render)
- Email alerts for at-risk students

## 🧑‍💻 Why This Project Matters
This project demonstrates:

- End-to-end ML pipeline development
- Data preprocessing skills
- Model training and evaluation
- Deployment knowledge
- UI + Backend integration
- GitHub portfolio readiness

