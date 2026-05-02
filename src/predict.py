import joblib
import pandas as pd

model = joblib.load("student_model.pkl")

new_student = pd.DataFrame([{
    "attendance": 82,
    "study_hours": 4,
    "assignment_score": 75,
    "quiz_score": 70,
    "previous_gpa": 3.1,
    "internet_access": 1,
    "gender": 1
}])

result = model.predict(new_student)

if result[0] == 1:
    print("Predicted: Pass")
else:
    print("Predicted: Fail")