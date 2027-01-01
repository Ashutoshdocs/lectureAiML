"""
LEVEL 3: Actual K-Means clustering using Scikit-learn.

Install:
    python -m pip install numpy scikit-learn

Run:
    python 03_sklearn_kmeans.py

K-Means is unsupervised: there are no PASS/FAIL labels supplied.
The algorithm groups customers based on similarity in their feature values.
"""

import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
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

# Pipeline scales features before clustering because their ranges can differ.
model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=2, random_state=42, n_init=10)
)

# fit() discovers groups from X. There is no y label array.
model.fit(X)

scaler = model.named_steps["standardscaler"]
kmeans = model.named_steps["kmeans"]

print("K-MEANS CUSTOMER CLUSTERING")
print("Number of clusters:", kmeans.n_clusters)

# K-Means assigns a cluster ID to every training row.
training_clusters = kmeans.labels_
print("\nTraining customer assignments:")
for customer_number, (customer, cluster_id) in enumerate(
    zip(X, training_clusters), start=1
):
    print(
        f"Customer {customer_number}: visits={customer[0]:.1f}, "
        f"spend={customer[1]:.1f} -> Cluster {cluster_id}"
    )

# K-Means centers are in scaled coordinates; inverse_transform converts
# them back to the original feature units for understandable display.
original_centers = scaler.inverse_transform(kmeans.cluster_centers_)
print("\nCluster centers in original units:")
for cluster_id, center in enumerate(original_centers):
    print(
        f"Cluster {cluster_id}: visits={center[0]:.2f}, "
        f"monthly spend={center[1]:.2f} thousand"
    )

# Ask for a new customer. The pipeline applies the training scaler
# and then K-Means assigns the nearest learned centroid.
visits = float(input("\nNew customer - visits per month: "))
spend = float(input("New customer - monthly spend (in thousands): "))
new_customer = np.array([[visits, spend]])

cluster_id = int(model.predict(new_customer)[0])
print("\nAssigned cluster:", cluster_id)

# transform() gives distances from the new customer to each centroid
# in the scaled feature space. The smallest distance identifies the cluster.
distances = model.transform(new_customer)[0]
print("Distance to each cluster center (scaled feature space):")
for number, value in enumerate(distances):
    print(f"Cluster {number}: {value:.3f}")

print("\nTeaching point:")
print("K-Means discovers groups from feature values without needing class labels.")
print("Cluster IDs are arbitrary and may change if data or initialization changes.")
