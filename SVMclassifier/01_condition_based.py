"""LEVEL 1: Human-written rules for a simple PASS/FAIL prediction.
Run: python 01_condition_based.py
"""
print("STUDENT RESULT - CONDITION BASED")
hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))

# These conditions are written by a human; no model is trained.
if hours >= 3 and attendance >= 75 and marks >= 40:
    result = "PASS"
elif hours >= 5 and marks >= 35:
    result = "PASS"
else:
    result = "FAIL"

print("Prediction:", result)
print("This program follows our rules. It does not learn from examples.")
