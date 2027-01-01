"""
LEVEL 3: K-NEAREST NEIGHBOURS USING SCIKIT-LEARN

Problem:
    Predict T-shirt size (M or L) from height and weight.

This version advances Program 2:
    - Same problem and same small example dataset.
    - Scikit-learn calculates neighbours and performs majority voting.
    - StandardScaler makes height and weight comparable for distance.
    - A Pipeline applies scaling consistently during training and prediction.

Install:
    python -m pip install numpy scikit-learn

Run:
    python 03_sklearn_knn.py
"""

import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

# Step 1: Training features.
# Each row represents one known customer:
# [height_cm, weight_kg]
X = np.array([
    [155, 48],
    [160, 52],
    [165, 58],
    [168, 62],
    [175, 75],
    [180, 82],
    [185, 88],
    [190, 95]
], dtype=float)

# Step 2: Correct labels for those customers.
# M = Medium, L = Large
y = np.array(["M", "M", "M", "M", "L", "L", "L", "L"])

# Step 3: Create the KNN workflow.
# First standardize the features, then apply KNN.
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

# Step 4: Store the examples and their known labels in the model.
# KNN is a lazy learner: it mainly stores the training examples.
model.fit(X, y)

print("\nKNN model is ready.")
print("It will compare a new customer with the stored examples.")

# Step 5: Ask for a new customer's measurements.
height = float(input("\nEnter height in cm: "))
weight = float(input("Enter weight in kg: "))

# Step 6: Put one customer into a 2D array.
new_customer = np.array([[height, weight]])

# Step 7: Predict the most common class among the nearest neighbours.
prediction = model.predict(new_customer)[0]

# Step 8: Get the vote proportions for each class among the neighbours.
probabilities = model.predict_proba(new_customer)[0]
class_labels = model.classes_

print("\n--- KNN RESULT ---")
print("Suggested T-shirt size:", prediction)

print("\nNeighbour vote proportions:")
for label, probability in zip(class_labels, probabilities):
    print(f"Size {label}: {probability:.2%}")

# Optional: show the nearest training examples and their distances.
# The input is scaled in the same way as the pipeline's first step.
scaler = model.named_steps["standardscaler"]
knn = model.named_steps["kneighborsclassifier"]

scaled_customer = scaler.transform(new_customer)
distances, indices = knn.kneighbors(scaled_customer)

print("\n--- NEAREST TRAINING CUSTOMERS ---")
for distance, index in zip(distances[0], indices[0]):
    print(
        f"Height: {X[index, 0]:.0f} cm, "
        f"Weight: {X[index, 1]:.0f} kg, "
        f"Known size: {y[index]}, "
        f"Scaled distance: {distance:.3f}"
    )

print("\nTeaching note:")
print("KNN predicts by looking at nearby examples and taking a vote.")
print("It does not learn weights and bias like Logistic Regression.")
