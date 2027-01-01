"""
LEVEL 3: Actual Agglomerative Hierarchical Clustering.

Install:
    python -m pip install numpy scikit-learn scipy matplotlib

Run:
    python 03_sklearn_hierarchical.py

The model groups the eight customers without target labels.
A dendrogram is also generated to show the merge hierarchy.
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler

# Each row: [visits_per_month, monthly_spend_in_thousands]
X = np.array([
    [2.0, 1.5],
    [3.0, 2.0],
    [2.5, 3.0],
    [7.0, 8.0],
    [8.0, 9.0],
    [9.0, 10.0],
    [6.0, 7.0],
    [4.0, 3.5],
])

# Scale the features so one numerical range does not dominate distance.
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Ward linkage merges clusters to minimise the increase in within-cluster
# variance. It is commonly used with Euclidean distance.
model = AgglomerativeClustering(
    n_clusters=2,
    linkage="ward"
)

# fit_predict() builds the hierarchy and returns a cluster ID for each row.
cluster_labels = model.fit_predict(X_scaled)

print("HIERARCHICAL CLUSTERING - AGGLOMERATIVE")
print("Number of clusters requested:", model.n_clusters)
print("Linkage method:", model.linkage)

print("\nCustomer assignments:")
for customer_number, (customer, cluster_id) in enumerate(
    zip(X, cluster_labels), start=1
):
    print(
        f"Customer {customer_number}: visits={customer[0]:.1f}, "
        f"spend={customer[1]:.1f} -> Cluster {cluster_id}"
    )

print("\nCluster averages in original units:")
for cluster_id in sorted(set(cluster_labels)):
    members = X[cluster_labels == cluster_id]
    average_visits = members[:, 0].mean()
    average_spend = members[:, 1].mean()
    print(
        f"Cluster {cluster_id}: visits={average_visits:.2f}, "
        f"monthly spend={average_spend:.2f} thousand"
    )

# A dendrogram visualises the order and distance at which clusters merge.
# scipy.linkage computes the hierarchical merge matrix.
Z = linkage(X_scaled, method="ward")

plt.figure(figsize=(10, 5))
dendrogram(
    Z,
    labels=[f"Customer {i}" for i in range(1, len(X) + 1)],
    leaf_rotation=0
)
plt.title("Customer Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Ward linkage distance (scaled feature space)")
plt.tight_layout()
plt.savefig("hierarchical_dendrogram.png", dpi=150)
print("\nDendrogram saved as: hierarchical_dendrogram.png")

# AgglomerativeClustering does not implement predict() for new samples.
# For this classroom demonstration, assign a new customer to the nearest
# cluster mean. This is a heuristic, not a native model prediction.
visits = float(input("\nNew customer - visits per month: "))
spend = float(input("New customer - monthly spend (in thousands): "))
new_customer = np.array([[visits, spend]])
new_scaled = scaler.transform(new_customer)

cluster_ids = sorted(set(cluster_labels))
scaled_centers = np.array([
    X_scaled[cluster_labels == cluster_id].mean(axis=0)
    for cluster_id in cluster_ids
])

distances = np.linalg.norm(scaled_centers - new_scaled[0], axis=1)
nearest_position = int(np.argmin(distances))
heuristic_cluster = cluster_ids[nearest_position]

print("Distance to each cluster mean (scaled space):",
      [round(float(value), 3) for value in distances])
print("Nearest-cluster-mean assignment:", heuristic_cluster)
print("Note: this is a teaching heuristic; AgglomerativeClustering has no predict() method.")
