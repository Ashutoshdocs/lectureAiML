"""LEVEL 1: Human-written rules. Run: python 01_condition_based.py"""
print("STUDENT RESULT - CONDITION BASED")
hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))

# These are our rules, not rules learned by a model.
if hours >= 3 and attendance >= 75 and marks >= 40:
    result = "PASS"
elif hours >= 5 and marks >= 35:
    result = "PASS"
else:
    result = "FAIL"

print("Prediction:", result)
print("The computer followed conditions written by a human. It did not learn.")
