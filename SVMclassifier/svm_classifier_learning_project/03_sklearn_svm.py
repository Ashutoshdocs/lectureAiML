"""
LEVEL 3: Actual Support Vector Machine classifier using Scikit-learn.

Install:
    python -m pip install numpy scikit-learn

Run:
    python 03_sklearn_svm.py

This example uses a tiny labelled dataset and a StandardScaler + SVC pipeline.
"""
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

# Each row: [study_hours_per_day, attendance_percent, previous_exam_marks]
X = np.array([
    [1, 45, 25],
    [2, 55, 30],
    [2, 65, 36],
    [3, 70, 42],
    [3, 80, 48],
    [4, 75, 50],
    [5, 85, 60],
    [6, 90, 70],
    [4, 60, 35],
    [7, 95, 82],
])

# 0 = FAIL, 1 = PASS; each label corresponds to the matching row in X.
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])

# Pipeline first standardizes features, then trains the SVM classifier.
# RBF kernel can learn curved/non-linear boundaries.
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)

# fit() learns the separating boundary from the labelled examples.
model.fit(X, y)

print("SUPPORT VECTOR MACHINE - LEVEL 3")
print("Kernel:", model.named_steps["svc"].kernel)
print("Number of support vectors per class:",
      model.named_steps["svc"].n_support_)
print("Total support vectors:",
      model.named_steps["svc"].support_vectors_.shape[0])

hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))

# One sample, three features: Scikit-learn expects a 2D array.
new_student = np.array([[hours, attendance, marks]])

prediction = int(model.predict(new_student)[0])
names = {0: "FAIL", 1: "PASS"}
print("\nPrediction:", names[prediction])

# decision_function returns the signed distance-like decision score.
# Its magnitude indicates confidence relative to the learned boundary,
# but it is not a calibrated probability.
decision_score = model.decision_function(new_student)[0]
print(f"Decision function score: {decision_score:.3f}")

# SVC does not provide predict_proba by default. Enabling probability=True
# adds probability calibration and extra training work; it is omitted here.
print("\nTeaching point:")
print("SVM learns a boundary that aims to separate the classes with a wide margin.")
print("Support vectors are the training examples that define the boundary.")
