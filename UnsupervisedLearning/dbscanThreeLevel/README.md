# DBSCAN — Three-Level Machine Learning Learning Project

This project teaches **DBSCAN (Density-Based Spatial Clustering of Applications with Noise)** in three stages:

1. Human-written conditions — understand how manually defined grouping works.
2. Manual DBSCAN — implement the central density-based logic using Python.
3. Scikit-learn DBSCAN — use the real machine-learning implementation.

The examples use only **8 customers** so that you can inspect every row and understand why points join a cluster or become noise.

---

## 1. The problem: why do we need DBSCAN?

Imagine an online store has customer activity data:

- How many times does a customer visit the store in a month?
- How much does the customer spend in a month?

You want to discover groups such as customers with similar behaviour. But you do not already know the group names, and you do not have a correct answer column.

This is an **unsupervised learning** problem:

- We provide input features.
- We do not provide target labels such as `Cluster A` or `Cluster B`.
- The algorithm looks for structure in the data.

### Why choose DBSCAN?

DBSCAN is useful when:

- Groups may have irregular or non-circular shapes.
- You do not want to specify the number of clusters in advance.
- You want the algorithm to identify isolated points as noise.
- You want to find dense regions separated by sparse regions.

For example, K-Means requires you to choose `K` and assigns every point to a cluster. DBSCAN can identify noise points that do not belong to a sufficiently dense region.

DBSCAN is not always the best choice. It can struggle when clusters have very different densities, and its distance parameters need careful selection.

---

## 2. Project structure

```text
dbscan_learning_project/
|
+-- 01_condition_based.py
+-- 02_manual_dbscan.py
+-- 03_sklearn_dbscan.py
+-- README.md
```

| File | What it teaches |
|---|---|
| `01_condition_based.py` | Grouping with rules written by a human |
| `02_manual_dbscan.py` | Distance, neighbourhoods, core points, cluster expansion and noise |
| `03_sklearn_dbscan.py` | Actual DBSCAN using Scikit-learn and a scatter plot |

---

## 3. Dataset

Each row represents one customer.

| Customer | Visits/month | Monthly spend (thousands) |
|---:|---:|---:|
| 1 | 2 | 1.2 |
| 2 | 3 | 1.5 |
| 3 | 4 | 1.8 |
| 4 | 5 | 2.0 |
| 5 | 8 | 5.5 |
| 6 | 9 | 6.0 |
| 7 | 10 | 6.5 |
| 8 | 4 | 8.5 |

There are only two features. The final customer has a combination of activity and spending that is far from the two obvious groups. It is included to discuss noise and outliers.

**Important:** These values are deliberately tiny and illustrative. They are not a real customer study, and the result depends on the parameters and scaling.

---

# LEVEL 1 — Human-written conditions

Run:

```bash
python 01_condition_based.py
```

The program contains conditions such as:

```python
if visits <= 5 and spend <= 2.5:
    return "Low activity / low spend"
elif visits >= 7 and spend >= 5:
    return "High activity / high spend"
else:
    return "Other"
```

### What is happening?

1. The program reads one customer row.
2. It takes the two feature values.
3. It checks the conditions in order.
4. It returns the first matching group.
5. It repeats for every customer.

This is ordinary rule-based programming, not machine learning. A human decides the thresholds. The computer does not discover them.

**Teaching question:** What happens if you change `spend <= 2.5` to `spend <= 3.0`?

---

# LEVEL 2 — Implement DBSCAN manually

Run:

```bash
python 02_manual_dbscan.py
```

This version implements the main DBSCAN process without importing Scikit-learn.

## 4. The important DBSCAN terms

### 4.1 Distance

The manual example uses Euclidean distance. For two points:

\[
A=(a_1,a_2), \quad B=(b_1,b_2)
\]

\[
d(A,B)=\sqrt{(a_1-b_1)^2+(a_2-b_2)^2}
\]

It measures straight-line distance in the feature space.

### 4.2 `eps`

`eps` is the maximum distance for another point to count as a neighbour.

If `eps = 2`, a point is in the neighbourhood when its distance from the selected point is less than or equal to 2.

A small `eps` creates smaller neighbourhoods. A large `eps` makes more points neighbours and may merge groups that should remain separate.

### 4.3 `min_samples`

`min_samples` is the minimum number of points required in the `eps` neighbourhood for a point to be a **core point**.

The count includes the point itself.

For example, if `min_samples = 3`, the point needs at least two other points within its `eps` radius, in addition to itself.

### 4.4 Core point

A core point has at least `min_samples` points in its `eps` neighbourhood.

Core points are the points that can expand a cluster.

### 4.5 Border point

A border point does not have enough neighbours to be a core point, but it is inside the neighbourhood of a core point.

It can belong to a cluster, but it does not expand that cluster.

### 4.6 Noise point

A noise point is not density-reachable from any core point. Scikit-learn represents noise with the label `-1`.

A point initially marked as noise can later be reached as a border point while another cluster is expanded.

---

## 5. How the manual program works

### Step 1 — Store the dataset

```python
customers = [
    [2, 1.2],
    [3, 1.5],
    ...
]
```

Each inner list is one customer: `[visits, spend]`.

### Step 2 — Calculate distance

```python
def distance(point_a, point_b):
    squared_differences = [
        (a - b) ** 2 for a, b in zip(point_a, point_b)
    ]
    return sqrt(sum(squared_differences))
```

- `def` creates a function.
- `zip()` pairs the first feature with the first feature, and so on.
- `a - b` calculates the difference for one feature.
- `** 2` squares that difference.
- `sum()` adds the squared differences.
- `sqrt()` takes the square root.

### Step 3 — Find neighbours

```python
def region_query(data, point_index, eps):
```

The function checks the selected point against every row. It returns the indexes of rows whose distance is at most `eps`.

The selected point itself is included because its distance from itself is zero.

### Step 4 — Start with unvisited points

```python
labels = [UNVISITED] * len(data)
```

Every point starts without a cluster label.

The program uses:
- `None` for unvisited.
- `-1` for noise.
- `0`, `1`, and so on for discovered clusters.

### Step 5 — Decide whether a point can start a cluster

```python
if len(neighbours) < min_samples:
    labels[point_index] = NOISE
```

If the neighbourhood is too small, the point cannot start a cluster. It is provisionally marked as noise.

### Step 6 — Expand a cluster

When a core point is found:

1. Create a new cluster ID.
2. Put its neighbours into a list called `seeds`.
3. Examine each seed.
4. If the seed is also a core point, add its neighbours.
5. Continue until no more points can be added.
6. Start looking for the next cluster.

This is the central DBSCAN idea: a cluster grows through connected dense neighbourhoods.

### Step 7 — Inspect a new point

The manual program asks for a new customer's values and lists existing observations within `eps`.

This is only a neighbourhood inspection. **It is not a full DBSCAN prediction.** Standard DBSCAN does not provide a native `predict()` method because the algorithm discovers clusters from the density structure of the fitted dataset.

---

# LEVEL 3 — Actual DBSCAN with Scikit-learn

## 6. Install dependencies

```bash
python -m pip install numpy scikit-learn matplotlib
```

Run:

```bash
python 03_sklearn_dbscan.py
```

The script prints cluster labels, core sample indexes, and saves a chart named `dbscan_clusters.png`.

## 7. Understand the Scikit-learn code

### Import the algorithm

```python
from sklearn.cluster import DBSCAN
```

`DBSCAN` is Scikit-learn's implementation of the algorithm.

### Prepare the feature matrix

```python
X = np.array([...], dtype=float)
```

- `X` is the feature matrix.
- Rows represent customers.
- Columns represent features.
- `dtype=float` stores the values as floating-point numbers.

There is no `y` target array because this is unsupervised clustering.

### Scale the data

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

DBSCAN relies on distances. If one feature has a much larger numeric range, it can dominate the distance calculation.

`StandardScaler` standardizes each feature using its mean and standard deviation.

- `fit()` learns the scaling statistics from the dataset.
- `transform()` applies the scaling.
- `fit_transform()` does both.

After scaling, `eps` is measured in the scaled feature space, not in the original units.

### Create the model

```python
model = DBSCAN(eps=0.9, min_samples=2)
```

- `eps=0.9`: maximum neighbour distance after scaling.
- `min_samples=2`: a point needs at least two points in its neighbourhood, including itself, to be a core point.

These values are selected for a small teaching dataset. They are not universal defaults.

### Discover clusters

```python
labels = model.fit_predict(X_scaled)
```

- `fit()` discovers the density structure.
- `predict()` is not a normal DBSCAN operation for unseen points.
- `fit_predict()` fits the model and returns a label for every training row.

Interpret labels as follows:

- `0`, `1`, etc. are cluster IDs.
- `-1` means noise.
- Cluster numbers are arbitrary identifiers, not rankings.

### Inspect core points

```python
model.core_sample_indices_
```

This contains the row indexes that Scikit-learn identified as core samples.

### Count clusters and noise

```python
cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
noise_count = np.sum(labels == -1)
```

The expression subtracts one when `-1` is present so noise is not counted as a cluster.

### Plot the result

The script uses Matplotlib to show each cluster and marks noise points with an `x`.

The chart uses the original feature values so the axes remain understandable to a learner. The clustering itself was performed on scaled values.

---

# 8. How DBSCAN handles noise

DBSCAN does not try to force every observation into a cluster.

- A point in a dense region can be a core point.
- A point near a core point can be a border point.
- An isolated point may be labelled noise (`-1`).

Noise does not necessarily mean bad data. It may represent:
- A genuine unusual customer.
- A rare but valid behaviour pattern.
- A measurement error.
- A customer from a group too sparse for the selected settings.

DBSCAN does not automatically know which explanation is correct. A human must investigate the context.

---

# 9. How to experiment in class

Change one setting at a time and run the program again.

| Experiment | What to observe |
|---|---|
| Reduce `eps` | Neighbourhoods shrink; clusters may split and more points may become noise |
| Increase `eps` | More points become neighbours; clusters may grow or merge |
| Increase `min_samples` | A denser neighbourhood is required; fewer points qualify as core points |
| Remove the unusual customer | Observe whether the noise count changes |
| Add a point near an existing group | Check whether it joins a dense region |
| Add a distant point | Check whether it becomes noise |
| Remove scaling in Level 3 | Observe how feature units affect distance |

For a fair experiment, change only one parameter at a time.

---

# 10. DBSCAN vs K-Means

| Feature | K-Means | DBSCAN |
|---|---|---|
| Must choose number of clusters? | Yes (`K`) | No |
| Detects noise explicitly? | No | Yes |
| Cluster shape | Best suited to compact, roughly spherical groups | Can find irregularly shaped dense regions |
| Main settings | `n_clusters` | `eps`, `min_samples` |
| Uses distance? | Yes | Yes |
| Sensitive to feature scale? | Yes | Yes |

DBSCAN can be a good choice when you expect dense groups and want to identify isolated observations. K-Means can be simpler when you expect compact groups and know how many clusters you want.

---

# 11. Important limitations

1. **Parameter sensitivity:** results can change significantly with `eps` and `min_samples`.
2. **Different densities:** one `eps` value may not work well when one cluster is dense and another is sparse.
3. **Feature scaling:** distance-based clustering is affected by units and scale.
4. **High dimensions:** distance becomes less informative in many high-dimensional datasets.
5. **Noise interpretation:** a noise label is not proof that a record is incorrect.
6. **No native prediction:** standard DBSCAN does not offer a normal `predict()` method for new observations.

---

## 12. Suggested teaching flow

1. Run Level 1 and ask: who wrote the grouping logic?
2. Run Level 2 and explain distance and neighbourhoods.
3. Draw a circle of radius `eps` around a point.
4. Explain why `min_samples` includes the point itself.
5. Distinguish core, border, and noise points.
6. Trace how a cluster expands from one core point to another.
7. Run Level 3 and compare the library output.
8. Change `eps` and `min_samples` to demonstrate how the discovered groups change.

**Main takeaway:** DBSCAN does not receive the correct group names. It discovers groups by looking for connected regions of sufficient point density, while leaving isolated observations as noise.
