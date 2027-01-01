"""
LEVEL 2: Simplified manual SVM decision-boundary demonstration.
Run: python 02_manual_svm.py

We manually choose a linear decision boundary in two dimensions:
    score = study_hours + 0.04 * attendance - 4.0
If score >= 0, predict PASS; otherwise FAIL.

This illustrates a linear classifier's score and decision boundary.
It is NOT a trained SVM: we manually choose the weights and bias,
do not solve the maximum-margin optimization problem, and do not
calculate a true support-vector margin.
"""

print("MANUAL LINEAR CLASSIFIER - SVM IDEA")
hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))

# A linear model computes: w1*x1 + w2*x2 + b
weight_hours = 1.0
weight_attendance = 0.04
bias = -4.0

score = (weight_hours * hours) + (weight_attendance * attendance) + bias

print(f"\nDecision score: {score:.2f}")
if score >= 0:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

print("\nThe decision boundary is where the score equals zero.")
print("In a real SVM, training data determines a maximum-margin boundary.")
