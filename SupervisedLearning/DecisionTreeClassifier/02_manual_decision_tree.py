"""LEVEL 2: A manually written decision tree. We choose the questions ourselves."""
study_hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks (0-100): "))

print("\nFollow the questions:")
if attendance < 60:
    print("Attendance < 60? YES")
    prediction = "FAIL"
else:
    print("Attendance < 60? NO")
    if study_hours < 3:
        print("Study hours < 3? YES")
        prediction = "FAIL"
    else:
        print("Study hours < 3? NO")
        if previous_marks < 45:
            print("Previous marks < 45? YES")
            prediction = "FAIL"
        else:
            print("Previous marks < 45? NO")
            prediction = "PASS"

print("Leaf reached:", prediction)
print("The questions and thresholds were chosen by us, not learned.")
