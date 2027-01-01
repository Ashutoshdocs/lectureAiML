"""
LEVEL 3: PCA USING SCIKIT-LEARN
Install: python -m pip install numpy scikit-learn matplotlib
Run:     python 03_sklearn_pca.py

Reduces four numeric features to two components, plots the result,
and transforms one new student using the already-fitted scaler and PCA.
"""
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA

FEATURES = ["study_hours", "attendance_percent",
            "assignment_score", "previous_marks"]

X = np.array([
    [2, 60, 55, 50], [3, 65, 60, 55],
    [4, 70, 65, 60], [5, 75, 70, 65],
    [6, 80, 78, 75], [7, 85, 82, 80],
    [8, 90, 88, 86], [9, 95, 92, 90],
], dtype=float)

print("LEVEL 3: SCIKIT-LEARN PCA")
print("Features:", FEATURES)
print("Original shape:", X.shape)

# Learn scaling statistics from the training data and scale its columns.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Learn two principal directions and transform the training observations.
pca = PCA(n_components=2)
X_reduced = pca.fit_transform(X_scaled)

print("\nReduced shape:", X_reduced.shape)
for i, row in enumerate(X_reduced, start=1):
    print(f"Student {i}: PC1={row[0]:.3f}, PC2={row[1]:.3f}")

print("\nExplained variance ratio:", pca.explained_variance_ratio_)
print("Total variance retained:",
      f"{pca.explained_variance_ratio_.sum():.2%}")

print("\nComponent loadings:")
for component_no, component in enumerate(pca.components_, start=1):
    print(f"PC{component_no}:")
    for feature, loading in zip(FEATURES, component):
        print(f"  {feature}: {loading:.3f}")

# Plot in the reduced two-dimensional space.
plt.figure(figsize=(8, 6))
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], s=90)
for i, (x, y) in enumerate(X_reduced, start=1):
    plt.annotate(f"Student {i}", (x, y), xytext=(5, 5),
                 textcoords="offset points")
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA: Four Features Reduced to Two")
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("pca_student_visualization.png", dpi=150)
print("\nChart saved as pca_student_visualization.png")
plt.show()

# New input must use the SAME fitted scaler and PCA transformation.
print("\nEnter a new student's details:")
try:
    new_row = np.array([[
        float(input("Study hours per day: ")),
        float(input("Attendance percentage: ")),
        float(input("Assignment score: ")),
        float(input("Previous marks: "))
    ]])
    new_scaled = scaler.transform(new_row)
    new_coordinates = pca.transform(new_scaled)
    print("New student's PC1:", round(new_coordinates[0, 0], 3))
    print("New student's PC2:", round(new_coordinates[0, 1], 3))
    print("These are coordinates, not a marks or pass/fail prediction.")
except ValueError:
    print("Please enter numeric values.")
