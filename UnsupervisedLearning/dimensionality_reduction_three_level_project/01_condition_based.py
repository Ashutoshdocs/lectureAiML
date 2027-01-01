"""
LEVEL 1: MANUAL FEATURE SELECTION
Run: python 01_condition_based.py

A human chooses which original columns to keep. This is feature selection,
not PCA or learned dimensionality reduction.
"""
students = [
    [2, 60, 55, 50], [3, 65, 60, 55],
    [4, 70, 65, 60], [5, 75, 70, 65],
    [6, 80, 78, 75], [7, 85, 82, 80],
    [8, 90, 88, 86], [9, 95, 92, 90],
]
features = ["study_hours", "attendance_percent",
            "assignment_score", "previous_marks"]

print("Original features:", features)
print("Original dimensions:", len(features))

# Human decision: retain study_hours and previous_marks.
selected_indexes = [0, 3]
selected_names = [features[i] for i in selected_indexes]
reduced = [[row[i] for i in selected_indexes] for row in students]

print("Human selected:", selected_names)
print("Reduced dimensions:", len(selected_names))
for i, row in enumerate(reduced, start=1):
    print(f"Student {i}: {row}")

print("\nWe kept existing columns. No new features were learned.")
