"""
LEVEL 1: CONDITION-BASED PREDICTION
Goal: Predict whether a student will PASS or FAIL using simple rules.

Run:
    python 01_condition_based.py

Teaching idea:
    The computer is NOT learning yet. We are writing the decision rule ourselves.
"""

# Small example dataset (used only to discuss the pattern)
# Each row: [study_hours, attendance_percent, previous_marks]
students = [
    [1, 50, 35],
    [2, 55, 40],
    [2.5, 60, 42],
    [3, 65, 45],
    [4, 75, 60],
    [5, 80, 65],
    [6, 85, 75],
    [7, 95, 90],
]

# Ask for details about a new student
study_hours = float(input("Enter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks (0-100): "))

# Human-written rules.
# These thresholds are examples for teaching, not real academic criteria.
if study_hours >= 4 and attendance >= 70 and previous_marks >= 50:
    prediction = 1
else:
    prediction = 0

print("\n--- CONDITION-BASED RESULT ---")
if prediction == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")

print("\nWhy did the program decide this?")
print("Study hours >= 4:", study_hours >= 4)
print("Attendance >= 70:", attendance >= 70)
print("Previous marks >= 50:", previous_marks >= 50)

print("\nImportant:")
print("We created the rules manually using if/else.")
print("The computer did not learn from the example dataset.")
