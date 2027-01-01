"""LEVEL 1: Condition-based PASS/FAIL. Rules are written by us, not learned."""
study_hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks (0-100): "))

if attendance < 60:
    prediction = "FAIL"
elif study_hours < 3:
    prediction = "FAIL"
elif previous_marks < 45:
    prediction = "FAIL"
else:
    prediction = "PASS"

print("Prediction:", prediction)
print("These rules were written manually; the computer did not learn them.")
