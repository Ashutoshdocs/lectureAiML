# Hierarchical Clustering — Three-Level Learning Project

A beginner-friendly project to understand **what Hierarchical Clustering is, why it is useful, and how it builds groups step by step**.

We use a small customer-segmentation example. Each customer has two features:

- Store visits per month
- Monthly spend (in thousands)

The dataset contains only **8 customers** so that every row and merge can be inspected in class. It is a teaching dataset, not a real business segmentation model.

---

## 1. Purpose: why do we need Hierarchical Clustering?

Imagine a shop has customer information but does not know the customer categories in advance.

The shop may want to discover:
- Customers who visit and spend relatively little.
- Customers who visit and spend more.
- Smaller subgroups inside those broader groups.

We do not have pre-existing labels such as LOW, MEDIUM, or HIGH. We want the algorithm to discover structure from the feature values.

This is an **unsupervised Machine Learning** problem called clustering.

K-Means asks us to choose K (the number of clusters) before fitting. Hierarchical Clustering offers another way: it builds a hierarchy of nested groups. We can inspect that hierarchy and choose where to cut it to obtain a desired number of clusters.

---

## 2. What is Hierarchical Clustering?

Hierarchical Clustering builds a tree-like structure of clusters.

There are two main approaches:

1. **Agglomerative (bottom-up):** start with every data point as its own cluster, then repeatedly merge the closest clusters.
2. **Divisive (top-down):** start with all points in one cluster, then repeatedly split clusters.

This project teaches **Agglomerative Hierarchical Clustering**, the commonly used beginner example.

### Simple analogy

Imagine eight people standing separately in a room:
1. Find the two people who are most similar and form a pair.
2. Find the next closest people/groups and merge them.
3. Continue building larger groups.
4. Eventually, everyone belongs to one large group.

The sequence of merges creates a hierarchy.

## 3. Important terms

| Term | Simple meaning |
|---|---|
| Hierarchical clustering | Builds nested groups of data points |
| Agglomerative | Bottom-up: start with individual points and merge |
| Divisive | Top-down: start with one group and split |
| Cluster | A group of similar data points |
| Linkage | Rule used to calculate distance between two clusters |
| Dendrogram | Tree diagram showing cluster merges |
| Merge distance | Distance at which two clusters are joined |
| Cut the dendrogram | Choose a merge level to obtain a set of clusters |
| Euclidean distance | Straight-line distance between two points |

---

## 4. Project structure

```text
hierarchical_clustering_learning_project/
|
|-- 01_condition_based.py
|-- 02_manual_hierarchical.py
|-- 03_sklearn_hierarchical.py
|-- README.md
```

The three programs use the same customer example and progressively introduce the algorithm.

---

# LEVEL 1 — Human-written customer grouping rules

File: `01_condition_based.py`

Run:

```bash
python 01_condition_based.py
```

The program asks for visits per month and monthly spending. It then uses conditions such as:

```python
if visits >= 7 and spend >= 8:
    segment = "HIGH ENGAGEMENT"
```

In plain English: if the customer visits at least seven times and spends at least eight thousand, assign HIGH ENGAGEMENT.

### Is this clustering?

No. These are rules selected by a human. The computer does not discover groups from data.

**Teaching point:** this is the business problem we want to solve more flexibly.

---

# LEVEL 2 — Manually implement Agglomerative Hierarchical Clustering

File: `02_manual_hierarchical.py`

Run:

```bash
python 02_manual_hierarchical.py
```

This program implements bottom-up clustering with Euclidean distance and **average linkage**.

## Step 1 — Customer data

```python
customers = [
    [2.0, 1.5],
    [3.0, 2.0],
    ...
]
```

Each row is one customer:

```text
[visits_per_month, monthly_spend_in_thousands]
```

There is no `y` label array. The algorithm only receives the feature values.

## Step 2 — Calculate Euclidean distance

```python
def euclidean(point_a, point_b):
```

This function calculates straight-line distance between two customer points.

For two-dimensional points \(A=(x_1,y_1)\) and \(B=(x_2,y_2)\):

\[
d(A,B)=\sqrt{(x_1-x_2)^2+(y_1-y_2)^2}
\]

A smaller value means the points are closer in this feature space.

## Step 3 — Understand linkage

When every cluster contains one point, distance between clusters is just point-to-point distance. Once clusters contain multiple points, we need a rule for calculating the distance between two groups.

This project uses **average linkage**:

> Calculate every pairwise distance between a point in cluster A and a point in cluster B, then take the average.

Other common linkage methods include:

| Linkage | How cluster distance is measured |
|---|---|
| Single | Minimum pairwise distance |
| Complete | Maximum pairwise distance |
| Average | Average of all pairwise distances |
| Ward | Merge that produces the smallest increase in within-cluster variance |

Different linkage choices can produce different hierarchies.

## Step 4 — Start with individual clusters

```python
clusters = [[index] for index in range(len(customers))]
```

Initially, each customer is its own cluster.

For eight customers, the starting structure is conceptually:

```text
Customer 1
Customer 2
Customer 3
Customer 4
Customer 5
Customer 6
Customer 7
Customer 8
```

The numbers stored in the clusters are indexes into the original `customers` list.

## Step 5 — Find the closest pair of clusters

```python
while len(clusters) > 1:
```

Keep merging while more than one cluster remains.

The nested loops compare every possible pair of current clusters. For each pair, `average_linkage_distance()` calculates the average distance.

The pair with the smallest distance is selected.

## Step 6 — Merge the selected clusters

```python
merged_cluster = cluster_a + cluster_b
```

This combines the customer indexes from both clusters.

The program removes the old two clusters and adds the merged cluster. It prints the merge number and distance so the class can follow the hierarchy.

## Step 7 — Continue until one cluster remains

The loop repeats:
1. Calculate distances between current clusters.
2. Find the closest pair.
3. Merge the pair.
4. Print the merge.

Eventually all customers belong to one root cluster. The complete sequence of merges is the hierarchy.

## Step 8 — Cut the hierarchy to get K=2

A hierarchy contains groups at many levels. To get two groups, we replay the merge process only until two clusters remain.

This is called **cutting the hierarchy**. In a dendrogram, it corresponds to drawing a horizontal line at a chosen height and seeing which branches remain separate.

## Step 9 — Enter a new customer

The manual program demonstrates assigning a new customer to the nearest average position of the two resulting groups.

Important: this is only a classroom heuristic. Hierarchical clustering does not naturally provide a general `predict()` method for new samples. The hierarchy is built from the training observations.

### Important limitation of Level 2

This implementation uses average linkage and checks all cluster pairs directly. It is intended for a tiny dataset so that the merge process is visible. It is not optimised for large datasets.

---

# LEVEL 3 — Actual Hierarchical Clustering using Scikit-learn

File: `03_sklearn_hierarchical.py`

Install:

```bash
python -m pip install numpy scikit-learn scipy matplotlib
```

Run:

```bash
python 03_sklearn_hierarchical.py
```

This program uses:
- `StandardScaler` to scale features.
- `AgglomerativeClustering` to create clusters.
- SciPy's `linkage()` and `dendrogram()` to calculate and visualise the merge hierarchy.
- Matplotlib to save the dendrogram image.

## Step 1 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
```

- `numpy` stores customer data in arrays.
- `matplotlib.pyplot` creates and saves the dendrogram plot.
- `linkage` calculates the hierarchical merge structure.
- `dendrogram` draws that structure.
- `AgglomerativeClustering` performs the clustering.
- `StandardScaler` standardizes the features.

## Step 2 — Prepare the feature matrix

```python
X = np.array([
    [2.0, 1.5],
    ...
])
```

Each row represents one customer with two features.

Again, there are no target labels. This is unsupervised learning.

## Step 3 — Scale the features

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Visits and spending can have different numerical ranges. Distance calculations can be dominated by features with larger scales.

`fit_transform()`:
1. Learns the mean and standard deviation from the training data.
2. Transforms the feature values to a comparable scale.

Scaling is especially important for distance-based clustering.

## Step 4 — Create the clustering model

```python
model = AgglomerativeClustering(
    n_clusters=2,
    linkage="ward"
)
```

| Parameter | Meaning |
|---|---|
| `n_clusters=2` | Return two final groups |
| `linkage="ward"` | Merge clusters to minimise the increase in within-cluster variance |

Ward linkage is commonly used with Euclidean distance. Unlike average linkage in Level 2, it uses a variance-based merge criterion. Therefore, the exact merges may differ between Level 2 and Level 3.

## Step 5 — Train and obtain cluster IDs

```python
cluster_labels = model.fit_predict(X_scaled)
```

`fit_predict()` builds the hierarchy and returns a cluster ID for each training customer.

There is no `y` label array because the algorithm discovers the groups itself.

Cluster IDs such as 0 and 1 are arbitrary identifiers. Cluster 0 is not automatically the better group.

## Step 6 — Inspect customer assignments

```python
zip(X, cluster_labels)
```

`zip()` pairs each original customer row with its assigned cluster ID. The loop prints the customer features and the discovered group.

## Step 7 — Inspect cluster averages

For each cluster, the code selects its members and calculates average visits and spending.

This helps us interpret the groups in the original business units.

These averages are descriptive summaries, not labels learned by the algorithm.

## Step 8 — Create a dendrogram

```python
Z = linkage(X_scaled, method="ward")
```

SciPy's `linkage()` calculates the hierarchical merge matrix.

```python
dendrogram(Z, labels=[...])
```

`dendrogram()` draws a tree diagram:
- Each leaf represents one customer.
- Branches show which customers or groups were merged.
- The height of a merge represents the linkage distance or criterion value.

The program saves the chart as:

```text
hierarchical_dendrogram.png
```

**Important:** The dendrogram is generated by SciPy using Ward linkage. It is a visualisation of the hierarchy, not a plot generated directly from the fitted Scikit-learn model object.

## Step 9 — Assign a new customer

`AgglomerativeClustering` does not implement `predict()` for new samples.

For teaching purposes, this program:
1. Calculates the mean position of each existing cluster in scaled feature space.
2. Scales the new customer's input using the already-fitted scaler.
3. Finds the nearest cluster mean.
4. Displays that cluster ID.

This is a **nearest-cluster-mean heuristic**, not a native hierarchical clustering prediction. It does not insert the new customer into or rebuild the original hierarchy.

---

## 5. What is a dendrogram?

A dendrogram is a tree diagram that shows the sequence in which clusters merge.

Imagine eight individual customer leaves:
1. The closest pair merges first.
2. Other close customers or groups merge.
3. Larger groups form.
4. Eventually one root contains all customers.

The vertical height at which two branches join indicates the merge distance/criterion value.

### How do we choose the number of clusters?

Draw an imaginary horizontal line across the dendrogram:
- Count how many separate vertical branches it crosses.
- That count is the number of clusters at that cut.

A larger cut height usually gives fewer clusters. A lower cut height gives more clusters.

There is no single universally correct cut. Use the dendrogram, domain knowledge, and validation measures to choose a useful grouping.

---

## 6. Linkage methods explained

| Method | Simple explanation |
|---|---|
| Single linkage | Distance between the closest pair of points across two clusters |
| Complete linkage | Distance between the farthest pair of points across two clusters |
| Average linkage | Average distance across all cross-cluster point pairs |
| Ward linkage | Merge with the smallest increase in within-cluster variance |

Level 2 uses average linkage. Level 3 uses Ward linkage. They are deliberately different so students can later experiment with how linkage changes the hierarchy.

---

## 7. Complete program flow

```text
Start
  |
  v
Import NumPy, Scikit-learn, SciPy, Matplotlib
  |
  v
Prepare customer feature matrix X
  |
  v
Scale the features
  |
  v
Create AgglomerativeClustering (K=2, Ward)
  |
  v
Call fit_predict(X_scaled)
  |
  +--> Start with individual observations
  |
  +--> Find closest clusters under Ward criterion
  |
  +--> Merge selected clusters
  |
  +--> Repeat until requested cluster count is reached
  |
  v
Display customer cluster assignments
  |
  v
Calculate cluster averages
  |
  v
Calculate full hierarchy using SciPy linkage
  |
  v
Draw and save dendrogram
  |
  v
Ask for a new customer
  |
  v
Use nearest cluster mean as a teaching heuristic
  |
  v
End
```

---

## 8. Hierarchical Clustering vs K-Means

| K-Means | Hierarchical Clustering |
|---|---|
| Requires K before fitting | Can build a hierarchy and choose a cut |
| Repeatedly updates centroids | Repeatedly merges or splits clusters |
| Uses centroids/means | Uses linkage between clusters |
| Does not naturally produce a dendrogram | Naturally represented by a dendrogram |
| Often efficient for larger datasets | Can be more computationally and memory intensive |
| New points can be assigned to nearest centroid | Standard agglomerative model has no native `predict()` |

Both are unsupervised clustering methods, but they build groups differently.

---

## 9. How does Hierarchical Clustering handle noise?

Hierarchical clustering can be affected by:
- Outliers that are far from most observations.
- Incorrect or irrelevant features.
- Features with very different scales.
- The selected linkage method.
- The distance metric.

Single linkage can create long chains of points. Ward linkage tends to favour compact groups. No linkage method is best for every dataset.

Hierarchical clustering does not automatically identify and remove noisy records.

---

## 10. Classroom experiments

1. Run Level 2 and inspect every printed merge.
2. Change the manual implementation from average linkage to single linkage.
3. Change Level 3 `n_clusters=2` to `n_clusters=3`.
4. Change Level 3 `linkage="ward"` to `linkage="average"`.
5. Temporarily remove StandardScaler and compare results.
6. Add an outlier customer and observe how the hierarchy changes.
7. Inspect the dendrogram and draw horizontal cuts at different heights.
8. Compare the groups produced by K-Means and Hierarchical Clustering.

When comparing runs, do not assume Cluster 0 always represents the same group. Cluster IDs can be swapped.

---

## 11. Limitations and responsible use

- Eight observations are only for understanding the algorithm.
- Hierarchical clustering can be expensive on large datasets.
- Results depend on distance and linkage choices.
- Outliers can influence the merge structure.
- A cluster ID has no inherent business meaning.
- The nearest-centroid assignment in the user-input section is only a teaching approximation.

A real customer segmentation project needs representative data, sensible features, domain interpretation, and validation.

---

## 12. Final teaching summary

1. Level 1: We create customer groups with manual conditions.
2. Level 2: We start with individual customers and manually merge the closest clusters.
3. Level 3: Scikit-learn performs Agglomerative Hierarchical Clustering.
4. Agglomerative means bottom-up merging.
5. Linkage defines how distance between clusters is calculated.
6. A dendrogram displays the merge hierarchy.
7. Cutting the dendrogram gives a chosen number of groups.
8. Unlike K-Means, hierarchical clustering does not require centroid updates.
