"""
LEVEL 3: REAL DBSCAN USING SCIKIT-LEARN

Install:
    python -m pip install numpy scikit-learn matplotlib

Run:
    python 03_sklearn_dbscan.py

The model groups dense regions and marks isolated observations as noise.
There are no target labels: DBSCAN is an unsupervised algorithm.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler

# Each row: [visits_per_month, monthly_spend_in_thousands]
X = np.array([
    [2, 1.2],
    [3, 1.5],
    [4, 1.8],
    [5, 2.0],
    [8, 5.5],
    [9, 6.0],
    [10, 6.5],
    [4, 8.5],  # unusual point
], dtype=float)

# DBSCAN uses distance. Scaling prevents one feature's numeric range
# from dominating the distance calculation.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# eps is measured in the scaled feature space.
model = DBSCAN(eps=0.9, min_samples=2)

# fit_predict both learns the density structure and returns cluster labels.
labels = model.fit_predict(X_scaled)

print("LEVEL 3: SCIKIT-LEARN DBSCAN")
print("Labels:", labels)
print("Core sample indexes:", model.core_sample_indices_)
print("-" * 55)

for index, (row, label) in enumerate(zip(X, labels), start=1):
    result = "NOISE / OUTLIER" if label == -1 else f"Cluster {label}"
    print(
        f"Customer {index}: visits={row[0]}, "
        f"spend={row[1]}k -> {result}"
    )

cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
noise_count = int(np.sum(labels == -1))
print(f"\nClusters found: {cluster_count}")
print(f"Noise points: {noise_count}")

# Visualize the result using the original feature values.
# Each cluster gets a separate scatter group; noise is shown with an x.
for label in sorted(set(labels)):
    mask = labels == label
    if label == -1:
        plt.scatter(
            X[mask, 0], X[mask, 1],
            marker="x", s=100, label="Noise"
        )
    else:
        plt.scatter(
            X[mask, 0], X[mask, 1],
            s=80, label=f"Cluster {label}"
        )

plt.xlabel("Visits per month")
plt.ylabel("Monthly spend (thousands)")
plt.title("DBSCAN Customer Clusters")
plt.legend()
plt.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig("dbscan_clusters.png", dpi=150)
print("\nChart saved as dbscan_clusters.png")
plt.show()

print(
    "\nNew-point note: sklearn DBSCAN has no standard predict() method. "
    "DBSCAN is based on the density structure of the fitted dataset."
)
