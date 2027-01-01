"""
LEVEL 2: Manual Agglomerative Hierarchical Clustering.
Run: python 02_manual_hierarchical.py

This teaching implementation uses:
    - Euclidean distance between customer points
    - Average linkage between clusters
    - Bottom-up (agglomerative) merging

At every step, merge the two clusters with the smallest average
pairwise distance. Continue until one cluster remains.

This is a small educational implementation for eight 2D points.
"""

customers = [
    [2.0, 1.5],
    [3.0, 2.0],
    [2.5, 3.0],
    [7.0, 8.0],
    [8.0, 9.0],
    [9.0, 10.0],
    [6.0, 7.0],
    [4.0, 3.5],
]

def euclidean(point_a, point_b):
    """Straight-line distance between two customer points."""
    return ((point_a[0] - point_b[0]) ** 2 +
            (point_a[1] - point_b[1]) ** 2) ** 0.5

def average_linkage_distance(cluster_a, cluster_b, points):
    """Average distance across every pair, one point from each cluster."""
    pair_distances = []
    for index_a in cluster_a:
        for index_b in cluster_b:
            pair_distances.append(euclidean(points[index_a], points[index_b]))
    return sum(pair_distances) / len(pair_distances)

def cluster_description(cluster):
    """Convert zero-based point indexes to readable customer numbers."""
    return [index + 1 for index in cluster]

# Start with each customer as its own cluster.
clusters = [[index] for index in range(len(customers))]

print("MANUAL AGGLOMERATIVE HIERARCHICAL CLUSTERING")
print("Linkage method: average")
print("Each customer starts as an individual cluster.")

merge_number = 1
while len(clusters) > 1:
    smallest_distance = float("inf")
    pair_to_merge = None

    # Check every possible pair of current clusters.
    for i in range(len(clusters)):
        for j in range(i + 1, len(clusters)):
            distance = average_linkage_distance(
                clusters[i], clusters[j], customers
            )
            if distance < smallest_distance:
                smallest_distance = distance
                pair_to_merge = (i, j)

    i, j = pair_to_merge
    cluster_a = clusters[i]
    cluster_b = clusters[j]

    print(
        f"Merge {merge_number}: "
        f"{cluster_description(cluster_a)} + "
        f"{cluster_description(cluster_b)} "
        f"(average distance = {smallest_distance:.3f})"
    )

    # Combine the two clusters.
    merged_cluster = cluster_a + cluster_b

    # Remove the higher index first so the lower index remains valid.
    clusters.pop(j)
    clusters.pop(i)
    clusters.append(merged_cluster)

    merge_number += 1

print("\nAll customers are now in one hierarchy/root cluster.")
print("The merge history shows how smaller groups formed larger groups.")

# For a simple new-customer demonstration, cut the hierarchy at K=2
# by replaying only the first n-K merges from the beginning.
requested_k = 2
cut_clusters = [[index] for index in range(len(customers))]

while len(cut_clusters) > requested_k:
    best_distance = float("inf")
    best_pair = None
    for i in range(len(cut_clusters)):
        for j in range(i + 1, len(cut_clusters)):
            distance = average_linkage_distance(
                cut_clusters[i], cut_clusters[j], customers
            )
            if distance < best_distance:
                best_distance = distance
                best_pair = (i, j)

    i, j = best_pair
    merged = cut_clusters[i] + cut_clusters[j]
    cut_clusters.pop(j)
    cut_clusters.pop(i)
    cut_clusters.append(merged)

print(f"\nCustomer groups when the hierarchy is cut at K={requested_k}:")
for cluster_id, cluster in enumerate(cut_clusters):
    print(f"Cluster {cluster_id}: customers {cluster_description(cluster)}")

# Demonstration only: assign a new point to the nearest cluster average.
# Agglomerative clustering itself does not provide a native predict() method.
new_visits = float(input("\nNew customer - visits per month: "))
new_spend = float(input("New customer - monthly spend (in thousands): "))
new_point = [new_visits, new_spend]

cluster_means = []
for cluster in cut_clusters:
    mean_visits = sum(customers[i][0] for i in cluster) / len(cluster)
    mean_spend = sum(customers[i][1] for i in cluster) / len(cluster)
    cluster_means.append([mean_visits, mean_spend])

distances = [euclidean(new_point, center) for center in cluster_means]
nearest_cluster = distances.index(min(distances))

print("Nearest cluster-average distances:", [round(d, 3) for d in distances])
print("Demonstration assignment to nearest cluster average:", nearest_cluster)
print("This last assignment is a simple extension, not a native hierarchical predict operation.")
