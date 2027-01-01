"""
LEVEL 2: K-Means clustering implemented manually.
Run: python 02_manual_kmeans.py

Features:
    visits per month
    monthly spend in thousands

This teaching implementation:
    1. Starts with two manually selected centroids.
    2. Measures Euclidean distance from each customer to each centroid.
    3. Assigns each customer to the nearest centroid.
    4. Recalculates each centroid as the mean of its assigned points.
    5. Repeats until assignments stop changing or max_iterations is reached.

This is a small, transparent K-Means implementation, not production code.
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

def distance(point_a, point_b):
    """Calculate Euclidean distance between two 2D points."""
    return ((point_a[0] - point_b[0]) ** 2 +
            (point_a[1] - point_b[1]) ** 2) ** 0.5

def assign_clusters(points, centers):
    """Return the index of the nearest centroid for each point."""
    assignments = []
    for point in points:
        distances = [distance(point, center) for center in centers]
        assignments.append(distances.index(min(distances)))
    return assignments

def update_centers(points, assignments, old_centers):
    """Move each centroid to the mean of the points assigned to it."""
    new_centers = []
    for cluster_id in range(len(old_centers)):
        members = [
            point for point, assigned_id in zip(points, assignments)
            if assigned_id == cluster_id
        ]

        # Keep the old center if no points were assigned to this cluster.
        if not members:
            new_centers.append(old_centers[cluster_id])
            continue

        mean_visits = sum(point[0] for point in members) / len(members)
        mean_spend = sum(point[1] for point in members) / len(members)
        new_centers.append([mean_visits, mean_spend])

    return new_centers

# Initial centroids are chosen manually for teaching.
centers = [
    [2.0, 2.0],
    [8.0, 9.0],
]

print("MANUAL K-MEANS CLUSTERING")
print("Features: [visits per month, monthly spend in thousands]")
print("Starting centroids:", centers)

max_iterations = 10

for iteration in range(max_iterations):
    assignments = assign_clusters(customers, centers)
    updated_centers = update_centers(customers, assignments, centers)

    print(f"\nIteration {iteration + 1}")
    print("Customer cluster assignments:", assignments)
    print("Updated centroids:", updated_centers)

    if updated_centers == centers:
        print("Centroids did not change; algorithm has converged.")
        centers = updated_centers
        break

    centers = updated_centers

print("\nFinal cluster centers:", centers)

# Ask for a new customer and assign it to the nearest final centroid.
new_visits = float(input("\nNew customer - visits per month: "))
new_spend = float(input("New customer - monthly spend (in thousands): "))
new_customer = [new_visits, new_spend]

final_distances = [distance(new_customer, center) for center in centers]
new_cluster = final_distances.index(min(final_distances))

print("\nDistance to each cluster center:", [round(d, 3) for d in final_distances])
print("Assigned cluster:", new_cluster)
print("\nTeaching point:")
print("K-Means groups similar examples using distance and repeatedly moves centroids.")
print("Cluster numbers are identifiers; they do not have built-in business meanings.")
