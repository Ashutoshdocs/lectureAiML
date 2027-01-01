"""
LEVEL 3: Actual Decision Tree Classifier using Scikit-learn.

Install:
    python -m pip install numpy scikit-learn matplotlib

Run:
    python 03_sklearn_decision_tree.py
"""
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt

# Each row: [study_hours, attendance_percent, previous_marks]
X = np.array([
    [1, 50, 35],
    [2, 55, 40],
    [2.5, 60, 42],
    [3, 65, 45],
    [4, 75, 60],
    [5, 80, 65],
    [6, 85, 75],
    [7, 95, 90],
    [2, 90, 80],
    [6, 50, 70]
], dtype=float)

# 0 = FAIL, 1 = PASS
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])

# Create the classifier. Limit depth to keep the tree small and readable.
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

# Train: the algorithm learns splits from the examples.
model.fit(X, y)

feature_names = ["study_hours", "attendance", "previous_marks"]
print("\n--- QUESTIONS LEARNED BY THE TREE ---")
print(export_text(model, feature_names=feature_names))

# Ask about one new student.
study_hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks (0-100): "))
new_student = np.array([[study_hours, attendance, previous_marks]])

# Predict class and estimated class proportions at the reached leaf.
prediction = model.predict(new_student)[0]
probabilities = model.predict_proba(new_student)[0]

print("\nPrediction:", "PASS" if prediction == 1 else "FAIL")
for class_label, probability in zip(model.classes_, probabilities):
    name = "PASS" if class_label == 1 else "FAIL"
    print(f"Probability estimate for {name}: {probability:.2%}")

# Show which leaf this student reaches.
print("Leaf node ID:", model.apply(new_student)[0])

# Draw and save the learned tree.
plt.figure(figsize=(14, 8))
plot_tree(
    model,
    feature_names=feature_names,
    class_names=["FAIL", "PASS"],
    filled=True,
    rounded=True
)
plt.title("Decision Tree: Student PASS / FAIL")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=150)
print("Tree diagram saved as decision_tree.png")
