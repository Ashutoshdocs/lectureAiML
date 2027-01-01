"""
LEVEL 2: FORMULA-BASED PROBABILITY
Goal: Use the same student problem, but replace the hard-coded PASS/FAIL
decision with a mathematical score and the sigmoid function.

Run:
    python 02_formula_based.py

Teaching idea:
    We choose weights and bias ourselves in this lesson.
    The program calculates a score, converts it to probability,
    and applies a 0.5 threshold. It still does NOT learn the weights.
"""

import math

# Ask for the same three inputs used in Level 1
study_hours = float(input("Enter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks (0-100): "))

# Step 1: Put the features on roughly comparable scales.
# These are simple manual divisions for teaching.
hours_scaled = study_hours / 7
attendance_scaled = attendance / 100
marks_scaled = previous_marks / 100

# Step 2: Choose weights and bias manually.
# These values are illustrative, not trained values.
weight_hours = 2.0
weight_attendance = 1.5
weight_marks = 1.5
bias = -2.5

# Step 3: Calculate the score z.
z = (
    weight_hours * hours_scaled
    + weight_attendance * attendance_scaled
    + weight_marks * marks_scaled
    + bias
)

# Step 4: Sigmoid converts any score into a value between 0 and 1.
def sigmoid(score):
    return 1 / (1 + math.exp(-score))

probability_pass = sigmoid(z)

# Step 5: Convert probability into a class using a threshold.
threshold = 0.5

if probability_pass >= threshold:
    prediction = "PASS"
else:
    prediction = "FAIL"

print("\n--- FORMULA-BASED RESULT ---")
print(f"Calculated score (z): {z:.3f}")
print(f"Probability of PASS: {probability_pass:.2%}")
print(f"Probability of FAIL: {(1 - probability_pass):.2%}")
print(f"Decision threshold: {threshold:.0%}")
print("Prediction:", prediction)

print("\nImportant:")
print("We used a formula and sigmoid, but selected weights and bias ourselves.")
print("The computer still has not learned from examples.")
