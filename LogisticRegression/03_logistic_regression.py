"""
LEVEL 3: REAL LOGISTIC REGRESSION
Goal: Train a model on examples so the algorithm learns the weights and bias.

Install:
    python -m pip install numpy scikit-learn

Run:
    python 03_logistic_regression.py

Teaching idea:
    This program advances Level 2:
      - same student problem
      - same three input features
      - probability and threshold-based classification
      - but now LogisticRegression learns its parameters from data

Note:
    This is a tiny demonstration dataset, not a reliable real-world predictor.
"""

import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Step 1: Training examples.
# X = input features:
# [study_hours_per_day, attendance_percent, previous_marks]
X = np.array([
    [1, 50, 35],
    [2, 55, 40],
    [2.5, 60, 42],
    [3, 65, 45],
    [4, 75, 60],
    [5, 80, 65],
    [6, 85, 75],
    [7, 95, 90]
], dtype=float)

# y = known answers: 0 means FAIL, 1 means PASS
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Step 2: Build a pipeline.
# StandardScaler learns scaling information from training data.
# LogisticRegression learns its weights and bias from X and y.
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

# Step 3: Train the model.
model.fit(X, y)

print("\nModel training completed.")
print("The algorithm has learned parameters from the examples.")

# Step 4: Ask for a new student's details.
study_hours = float(input("\nEnter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks (0-100): "))

new_student = np.array([[study_hours, attendance, previous_marks]])

# Step 5: Predict the class and class probabilities.
predicted_class = model.predict(new_student)[0]
probabilities = model.predict_proba(new_student)[0]

# classes_ gives the class order used by the model.
class_labels = model.classes_
probability_by_class = dict(zip(class_labels, probabilities))

probability_fail = probability_by_class[0]
probability_pass = probability_by_class[1]

print("\n--- LOGISTIC REGRESSION RESULT ---")
print(f"Probability of FAIL: {probability_fail:.2%}")
print(f"Probability of PASS: {probability_pass:.2%}")

if predicted_class == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

print("\n--- WHAT HAPPENED? ---")
print("1. fit(X, y) trained the model using the examples.")
print("2. StandardScaler prepared the feature scales.")
print("3. Logistic Regression learned weights and bias.")
print("4. predict_proba() returned class probabilities.")
print("5. predict() returned the predicted class.")

print("\nTeaching note:")
print("With only 8 examples, this is a learning demonstration.")
print("Do not use it to make real decisions about students.")
