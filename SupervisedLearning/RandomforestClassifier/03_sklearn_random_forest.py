"""
LEVEL 3: Actual Random Forest Classifier using Scikit-learn.
Install: python -m pip install numpy scikit-learn
Run:     python 03_sklearn_random_forest.py
"""
import numpy as np
from sklearn.ensemble import RandomForestClassifier

# Each row: [study_hours_per_day, attendance_percent, previous_exam_marks]
X = np.array([
    [1, 45, 25],
    [2, 60, 32],
    [2, 70, 38],
    [3, 75, 45],
    [4, 80, 52],
    [5, 85, 60],
    [6, 90, 68],
    [3, 55, 30],
    [5, 65, 48],
    [7, 95, 80],
])

# 0 = FAIL, 1 = PASS. Each label belongs to the row at the same index in X.
y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1])

model = RandomForestClassifier(
    n_estimators=5,  # Number of decision trees in the forest
    max_depth=3,     # Limit each tree's depth
    random_state=42, # Make this demonstration repeatable
    bootstrap=True   # Train each tree on a bootstrap sample of rows
)

# fit() trains the forest using examples and their known labels.
model.fit(X, y)

print("RANDOM FOREST CLASSIFIER")
print("Number of trained trees:", len(model.estimators_))

hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))

# Scikit-learn expects a 2D array: rows first, then feature columns.
new_student = np.array([[hours, attendance, marks]])
names = {0: "FAIL", 1: "PASS"}

# predict() returns the final class chosen by the forest.
prediction = int(model.predict(new_student)[0])
print("\nFinal forest prediction:", names[prediction])

# Show each individual tree's vote to make majority voting visible.
tree_votes = []
for number, tree in enumerate(model.estimators_, start=1):
    vote = int(tree.predict(new_student)[0])
    tree_votes.append(vote)
    print(f"Tree {number} vote: {names[vote]}")

print("\nPASS votes:", tree_votes.count(1))
print("FAIL votes:", tree_votes.count(0))

# These estimates are based on the proportion of tree votes for each class.
probabilities = model.predict_proba(new_student)[0]
print("\nForest class probability estimates:")
for class_id, probability in zip(model.classes_, probabilities):
    print(f"{names[int(class_id)]}: {probability:.0%}")

# Feature importance summarises impurity reduction across the fitted trees.
print("\nFeature importance (not proof of causation):")
for feature, importance in zip(
    ["study_hours", "attendance", "previous_marks"],
    model.feature_importances_
):
    print(f"{feature}: {importance:.3f}")
