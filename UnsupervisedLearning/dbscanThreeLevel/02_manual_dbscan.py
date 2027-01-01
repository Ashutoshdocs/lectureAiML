"""
LEVEL 2: MANUAL DBSCAN (TEACHING IMPLEMENTATION)

DBSCAN = Density-Based Spatial Clustering of Applications with Noise.

Core ideas:
    1. eps: maximum distance for two points to be neighbours.
    2. min_samples: minimum number of points in an eps-neighbourhood
       for a point to be a core point. This count includes the point itself.
    3. Core point: has at least min_samples neighbours in its eps radius.
    4. Border point: is near a core point but does not have enough
       neighbours to be a core point itself.
    5. Noise point: is not density-reachable from a cluster.

This file implements Euclidean distance and DBSCAN without Scikit-learn.
It is intended to make the mechanics visible, not to replace a production
implementation.

Run:
    python 02_manual_dbscan.py
"""

from math import sqrt

# Each row: [visits_per_month, monthly_spend_in_thousands]
customers = [
    [2, 1.2],
    [3, 1.5],
    [4, 1.8],
    [5, 2.0],
    [8, 5.5],
    [9, 6.0],
    [10, 6.5],
    [4, 8.5],  # isolated point: likely noise with the settings below
]

EPS = 2.0
MIN_SAMPLES = 3

UNVISITED = None
NOISE = -1


def distance(point_a, point_b):
    """Calculate straight-line Euclidean distance between two points."""
    squared_differences = [
        (a - b) ** 2 for a, b in zip(point_a, point_b)
    ]
    return sqrt(sum(squared_differences))


def region_query(data, point_index, eps):
    """Return indexes of all points within eps, including the point itself."""
    neighbours = []

    for other_index, other_point in enumerate(data):
        if distance(data[point_index], other_point) <= eps:
            neighbours.append(other_index)

    return neighbours


def dbscan(data, eps, min_samples):
    """Return one cluster label per row. -1 means noise."""
    labels = [UNVISITED] * len(data)
    cluster_id = 0

    for point_index in range(len(data)):
        # A point already assigned to a cluster or identified as noise
        # does not need to start a new cluster.
        if labels[point_index] is not UNVISITED:
            continue

        neighbours = region_query(data, point_index, eps)

        # Not enough nearby points: mark as noise for now.
        if len(neighbours) < min_samples:
            labels[point_index] = NOISE
            continue

        # This point is a core point, so begin a new cluster.
        labels[point_index] = cluster_id
        seeds = list(neighbours)
        seed_position = 0

        # Expand the cluster by examining the neighbours of each seed.
        while seed_position < len(seeds):
            neighbour_index = seeds[seed_position]
            seed_position += 1

            # A point previously marked noise can be a border point
            # of this cluster. Reassign it to the cluster.
            if labels[neighbour_index] == NOISE:
                labels[neighbour_index] = cluster_id

            if labels[neighbour_index] is not UNVISITED:
                continue

            labels[neighbour_index] = cluster_id
            neighbour_neighbours = region_query(
                data, neighbour_index, eps
            )

            # Only a core point can expand the cluster further.
            if len(neighbour_neighbours) >= min_samples:
                for candidate in neighbour_neighbours:
                    if candidate not in seeds:
                        seeds.append(candidate)

        cluster_id += 1

    return labels


print("LEVEL 2: MANUAL DBSCAN")
print(f"eps={EPS}, min_samples={MIN_SAMPLES}")
print("-" * 55)

labels = dbscan(customers, EPS, MIN_SAMPLES)

for index, (customer, label) in enumerate(zip(customers, labels), start=1):
    result = "NOISE / OUTLIER" if label == NOISE else f"Cluster {label}"
    print(
        f"Customer {index}: visits={customer[0]}, "
        f"spend={customer[1]}k -> {result}"
    )

print("\nEnter a new customer to inspect its nearest existing points.")
try:
    visits = float(input("Visits per month: "))
    spend = float(input("Monthly spend (thousands): "))
    new_point = [visits, spend]

    nearby = []
    for index, existing in enumerate(customers, start=1):
        d = distance(new_point, existing)
        if d <= EPS:
            nearby.append((index, d, labels[index - 1]))

    if not nearby:
        print("No existing customer is within eps.")
        print("DBSCAN does not automatically create a cluster for this point.")
    else:
        print("Existing customers within eps:")
        for index, d, label in nearby:
            label_text = "noise" if label == NOISE else f"cluster {label}"
            print(f"  Customer {index}: distance={d:.2f}, label={label_text}")
        print(
            "This is a neighbourhood inspection only. Standard DBSCAN "
            "does not provide a native predict() method for new points."
        )
except ValueError:
    print("Please enter numeric values.")
