import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ---------------------------
# CREATE FOLDERS AUTOMATICALLY
# ---------------------------
os.makedirs("models", exist_ok=True)
os.makedirs("outputs", exist_ok=True)
os.makedirs("images", exist_ok=True)

print("\n📊 Generating Synthetic Student Dataset...\n")

# ---------------------------
# 1. DATA GENERATION
# ---------------------------
np.random.seed(42)
n = 1000

df = pd.DataFrame({
    "attendance": np.random.randint(50, 100, n),
    "study_hours": np.random.randint(1, 10, n),
    "assignment_score": np.random.randint(40, 100, n),
    "quiz_score": np.random.randint(30, 100, n),
    "previous_gpa": np.round(np.random.uniform(1.5, 4.0, n), 2),
    "internet_access": np.random.choice(["Yes", "No"], n),
    "gender": np.random.choice(["Male", "Female"], n)
})

# ---------------------------
# 2. LABEL CREATION (REALISTIC RULE)
# ---------------------------
score = (
    df["attendance"] * 0.25 +
    df["study_hours"] * 5 +
    df["assignment_score"] * 0.25 +
    df["quiz_score"] * 0.25 +
    df["previous_gpa"] * 10
)

df["result"] = np.where(score > 75, "Pass", "Fail")

# Save dataset
df.to_csv("data/student_data.csv", index=False)

print("✅ Dataset Created")

# ---------------------------
# 3. EDA VISUALIZATIONS (AUTO IMAGES)
# ---------------------------

plt.figure()
sns.countplot(x="result", data=df)
plt.title("Pass vs Fail Distribution")
plt.savefig("images/class_distribution.png")

plt.figure()
sns.scatterplot(x="study_hours", y="assignment_score", hue="result", data=df)
plt.title("Study Hours vs Assignment Score")
plt.savefig("images/study_vs_assignment.png")

plt.figure(figsize=(10, 6))  # 🔥 important fix

sns.heatmap(
    df.corr(numeric_only=True),
    annot=True,
    cmap="coolwarm",
    linewidths=0.5,
    fmt=".2f"
)

plt.title("Correlation Heatmap", fontsize=14)

# 🔥 fix label visibility
plt.xticks(rotation=45, ha="right")
plt.yticks(rotation=0)

plt.tight_layout()  # 🔥 prevents cutting

plt.savefig("images/correlation_heatmap.png", dpi=300, bbox_inches="tight")
plt.close()

print("📈 EDA Images Saved")

# ---------------------------
# 4. PREPROCESSING
# ---------------------------
le1 = LabelEncoder()
le2 = LabelEncoder()
le3 = LabelEncoder()

df["internet_access"] = le1.fit_transform(df["internet_access"])
df["gender"] = le2.fit_transform(df["gender"])
df["result"] = le3.fit_transform(df["result"])

X = df.drop("result", axis=1)
y = df["result"]

# ---------------------------
# 5. TRAIN TEST SPLIT
# ---------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------
# 6. MODEL TRAINING
# ---------------------------
model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)

# ---------------------------
# 7. PREDICTION + EVALUATION
# ---------------------------
y_pred = model.predict(X_test)

acc = accuracy_score(y_test, y_pred)

report = classification_report(y_test, y_pred)

print("\n🎯 Accuracy:", acc)

# Save evaluation
with open("outputs/report.txt", "w") as f:
    f.write("ACCURACY: " + str(acc) + "\n\n")
    f.write(report)

# Confusion Matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure()
sns.heatmap(cm, annot=True, fmt="d")
plt.title("Confusion Matrix")
plt.savefig("images/confusion_matrix.png")

# ---------------------------
# 8. SAVE MODEL
# ---------------------------
joblib.dump(model, "models/student_model.pkl")

print("\n✅ Model Saved")

# ---------------------------
# 9. SAMPLE PREDICTION
# ---------------------------
sample = pd.DataFrame([{
    "attendance": 85,
    "study_hours": 6,
    "assignment_score": 78,
    "quiz_score": 70,
    "previous_gpa": 3.2,
    "internet_access": 1,
    "gender": 1
}])

pred = model.predict(sample)

print("\n🧪 Sample Prediction:", "Pass" if pred[0] == 1 else "Fail")

print("\n🚀 PROJECT RUN COMPLETE — ALL OUTPUTS GENERATED AUTOMATICALLY")