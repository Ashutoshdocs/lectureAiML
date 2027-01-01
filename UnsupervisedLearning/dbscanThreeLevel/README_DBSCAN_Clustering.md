# Level 3: DBSCAN Clustering with Scikit-learn

A beginner-friendly teaching guide for the Python program `03_sklearn_dbscan.py`.

This practical uses **DBSCAN** (Density-Based Spatial Clustering of Applications with Noise) to group customers based on two numerical features:

- Visits per month.
- Monthly spend (in thousands).

DBSCAN is an **unsupervised learning** algorithm. It does not need target labels. It looks for regions where data points are sufficiently close together and marks observations in sparse regions as noise.

The supplied program also creates a scatter plot named `dbscan_clusters.png`.

---

## 1. What will we build?

We provide eight customer records:

| Customer | Visits per month | Monthly spend (thousands) |
|---:|---:|---:|
| 1 | 2 | 1.2 |
| 2 | 3 | 1.5 |
| 3 | 4 | 1.8 |
| 4 | 5 | 2.0 |
| 5 | 8 | 5.5 |
| 6 | 9 | 6.0 |
| 7 | 10 | 6.5 |
| 8 | 4 | 8.5 |

The last point is deliberately unusual compared with the other records. The script uses DBSCAN to identify dense groups and possible noise.

The model is configured with:

```python
DBSCAN(eps=0.9, min_samples=2)
```

The program:

1. Scales the two customer features.
2. Finds dense regions using DBSCAN.
3. Assigns a cluster label to each training point.
4. Marks noise points with the label `-1`.
5. Prints cluster and noise counts.
6. Saves a scatter plot of the results.

> **Important:** This is a tiny teaching dataset. DBSCAN's output depends on the chosen parameters and the feature scaling. A point labelled as noise is not necessarily a bad customer or an incorrect record; it is simply not density-connected to a cluster under the selected settings.

## 2. Requirements and execution

### Install the libraries

```bash
python -m pip install numpy scikit-learn matplotlib
```

### Run the program

Save the supplied Python code as:

```text
03_sklearn_dbscan.py
```

Run:

```bash
python 03_sklearn_dbscan.py
```

The program prints the cluster labels, core sample indexes, customer assignments, number of clusters, and number of noise points.

It saves the chart as:

```text
dbscan_clusters.png
```

The chart is saved in the current working directory. `plt.show()` then attempts to display it using the active Matplotlib environment.

---

## 3. What is clustering?

Clustering is an unsupervised machine-learning technique that groups similar data points.

Imagine a business wants to understand its customers using:

- How often they visit.
- How much they spend.

Instead of telling the computer which customer belongs to which group, we provide the feature values and ask the algorithm to discover patterns.

### Supervised versus unsupervised learning

| Supervised learning | Unsupervised learning |
|---|---|
| Training data includes features and known target labels | Training data contains features but no target labels |
| Learns to predict a known answer | Finds patterns or structure |
| Examples: classification and regression | Examples: clustering and dimensionality reduction |
| Often uses `fit(X, y)` | Often uses `fit(X)` |

In this practical:

- `X` contains the customer features.
- There is no target array `y`.
- DBSCAN discovers the clusters and possible noise points.

---

## 4. What is DBSCAN?

DBSCAN stands for:

**Density-Based Spatial Clustering of Applications with Noise**

It groups points that are located in sufficiently dense regions.

Unlike K-Means, DBSCAN does not require us to specify the number of clusters in advance.

Instead, it uses two important parameters:

- `eps`: the neighbourhood radius.
- `min_samples`: the minimum number of points required in an `eps` neighbourhood for a point to be a core point.

DBSCAN can discover clusters with irregular shapes and can identify isolated observations as noise.

### A simple analogy

Imagine customers plotted on a chart:

- Horizontal axis: visits per month.
- Vertical axis: monthly spend.

If many customers are located close to one another, they form a dense region.

If a customer is far away from all dense regions, DBSCAN may mark that customer as noise.

The algorithm is not asking, "How many groups should I create?" It is asking, "Where are the sufficiently dense regions?"

---

## 5. The three types of points in DBSCAN

DBSCAN classifies observations using three concepts.

### 1. Core point

A point is a **core point** if its `eps` neighbourhood contains at least `min_samples` points.

In scikit-learn, the point itself is included in this count.

For example, with:

```python
DBSCAN(eps=0.9, min_samples=2)
```

a point is a core point if at least two samples, including itself, are within distance `0.9`.

### 2. Border point

A point is a **border point** if:

- It is not a core point itself.
- It lies within the `eps` neighbourhood of a core point.

A border point can be part of a cluster even though its own neighbourhood does not contain enough points to make it a core point.

### 3. Noise point

A point is a **noise point** if it is neither:

- A core point, nor
- A border point connected to a core point.

Scikit-learn represents noise using the label:

```python
-1
```

A noise point is not assigned to any cluster.

### Conceptual illustration

```text
       Dense region
     o  o  o
    o  CORE o
     o  o  o
          \
           o  Border point


                         x
                      Noise point
```

This is a conceptual sketch. DBSCAN's actual classification is determined by distances and neighbourhood counts in the scaled feature space.

---

## 6. How does DBSCAN work?

DBSCAN follows a density-based process.

### Step 1: Choose `eps`

`eps` defines the maximum distance for two points to be considered neighbours.

For this program:

```python
eps=0.9
```

The distance is measured in the scaled feature space because the script scales the data before clustering.

### Step 2: Choose `min_samples`

`min_samples` defines how many observations must be present in a point's `eps` neighbourhood for that point to qualify as a core point.

For this program:

```python
min_samples=2
```

The count includes the point itself.

### Step 3: Find core points

DBSCAN examines the neighbourhood of each point.

If the number of samples in the neighbourhood is at least `min_samples`, the point is a core point.

### Step 4: Connect dense regions

Core points that are density-connected are grouped into the same cluster.

A cluster can expand through chains of neighbouring core points.

### Step 5: Include border points

A non-core point that lies within the neighbourhood of a core point can be assigned to that core point's cluster.

### Step 6: Mark remaining points as noise

Points that are not density-reachable from any core point are labelled `-1`.

The result is a set of clusters plus any noise points.

---

## 7. Understanding `eps` and `min_samples`

These two parameters strongly influence the result.

### `eps` — neighbourhood radius

```python
DBSCAN(eps=0.9, min_samples=2)
```

`eps` controls how close two points must be to count as neighbours.

- If `eps` is too small, many points may be marked as noise, and clusters may split.
- If `eps` is too large, separate groups may be joined into one large cluster.

### `min_samples` — density requirement

`min_samples` controls how many points must be present in a neighbourhood for its central point to be a core point.

- A smaller value makes it easier for points to become core points.
- A larger value requires denser regions and may mark more observations as noise.

There is no universally correct combination. Values should be tested using the dataset, feature scales, domain knowledge, and clustering quality.

---

## 8. Why do we use StandardScaler?

DBSCAN is distance-based. A feature with a much larger numerical range can dominate the distance calculation.

The program uses:

```python
StandardScaler()
```

StandardScaler transforms each feature so that it has approximately:

- Mean = 0.
- Standard deviation = 1.

The formula is:

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- \(x\) = original feature value.
- \(\mu\) = mean of the feature in the training data.
- \(\sigma\) = standard deviation of the feature.
- \(z\) = scaled value.

### Example

Suppose a feature has:

- Mean = 5.
- Standard deviation = 2.
- Customer value = 9.

Then:

$$
z=\frac{9-5}{2}=2
$$

The scaled value is 2 standard deviations above the mean.

### Why does scaling matter to DBSCAN?

DBSCAN uses distances to decide which observations are neighbours.

If one feature is measured in small values and another in very large values, the larger-scale feature may dominate Euclidean distance.

Scaling makes the two features more comparable numerically.

**Important:** Scaling changes the geometry of the data and therefore can change the clusters. The `eps` value must be selected for the scaled feature space, not copied blindly from an unscaled example.

---

## 9. The distance used by DBSCAN

With the default Euclidean metric, the distance between two observations with two features is:

$$
d(P,Q)=\sqrt{(x_1-y_1)^2+(x_2-y_2)^2}
$$

Where:

- \(P=(x_1,x_2)\) is one customer.
- \(Q=(y_1,y_2)\) is another customer.

After StandardScaler, these coordinates are scaled feature values.

Two points are neighbours when:

$$
d(P,Q)\leq \varepsilon
$$

Here, \(\varepsilon\) is the value supplied through `eps`.

---

## 10. Understand the Python program step by step

### Step 1: Import the required libraries

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN
from sklearn.preprocessing import StandardScaler
```

**`numpy`**

- Provides numerical arrays and mathematical operations.
- Used to store customer records and count noise points.

**`matplotlib.pyplot`**

- Provides plotting functions.
- Used to draw and save the customer scatter plot.

**`DBSCAN`**

- Implements the DBSCAN clustering algorithm.
- Finds dense regions and marks observations that do not belong to a cluster as noise.

**`StandardScaler`**

- Standardises features using their means and standard deviations.
- Helps prevent a feature's numerical range from dominating distance calculations.

### Step 2: Create the customer dataset

```python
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
```

Each row represents one customer.

The feature order is:

```text
[visits_per_month, monthly_spend_in_thousands]
```

For example:

```python
[2, 1.2]
```

means:

- 2 visits per month.
- 1.2 thousand in monthly spend.

`np.array()` converts the list of rows into a NumPy array.

**`dtype=float`**

Ensures that the array stores floating-point values, even though some input values are written as integers.

The last record is deliberately unusual compared with the two apparent groups. It is included to demonstrate how DBSCAN can identify noise.

### Step 3: Create a StandardScaler object

```python
scaler = StandardScaler()
```

This creates the scaler.

It has not yet learned the feature means and standard deviations. That happens when `fit_transform()` is called.

### Step 4: Scale the customer data

```python
X_scaled = scaler.fit_transform(X)
```

`fit_transform()` combines two operations:

**`fit(X)`**

- Calculates the mean of each feature.
- Calculates the standard deviation of each feature.
- Stores these statistics in the scaler.

**`transform(X)`**

- Uses the stored statistics to scale the data.

The scaled data is stored in `X_scaled`.

The original `X` remains unchanged. This is useful because the program uses the original values when printing customers and plotting the results.

### Step 5: Create the DBSCAN model

```python
model = DBSCAN(eps=0.9, min_samples=2)
```

This creates the DBSCAN clustering model.

**`eps=0.9`**

Sets the maximum neighbourhood distance to 0.9 in the scaled feature space.

**`min_samples=2`**

Requires at least two samples, including the point itself, in the neighbourhood for a point to be a core point.

The algorithm will use these parameters to identify dense regions.

### Step 6: Fit the model and obtain cluster labels

```python
labels = model.fit_predict(X_scaled)
```

`fit_predict()` performs clustering on the supplied scaled data and returns a cluster label for each training observation.

Possible label values include:

- `0`, `1`, `2`, etc. for discovered clusters.
- `-1` for noise.

For example, an output might look like:

```text
[0 0 0 0 1 1 1 -1]
```

This is an illustrative format, not a guaranteed result. The actual labels depend on the data, scaling, and DBSCAN parameters.

**Important:** Cluster IDs are arbitrary identifiers. Cluster `0` is not inherently better or more important than cluster `1`.

### Step 7: Print the labels and core sample indexes

```python
print("LEVEL 3: SCIKIT-LEARN DBSCAN")
print("Labels:", labels)
print("Core sample indexes:", model.core_sample_indices_)
print("-" * 55)
```

**`labels`**

Contains the cluster assignment for every training row.

**`model.core_sample_indices_`**

Contains the indexes of the observations identified as core samples.

These indexes refer to positions in the training array, starting at zero.

For example, index `0` refers to the first customer row.

**`"-" * 55`**

Repeats the hyphen character 55 times to create a visual separator in the terminal.

### Step 8: Print each customer's result

```python
for index, (row, label) in enumerate(zip(X, labels), start=1):
    result = "NOISE / OUTLIER" if label == -1 else f"Cluster {label}"
    print(
        f"Customer {index}: visits={row[0]}, "
        f"spend={row[1]}k -> {result}"
    )
```

Break it down:

**`zip(X, labels)`**

Pairs each original customer row with its cluster label.

**`enumerate(..., start=1)`**

Adds a customer number beginning at 1.

**`row[0]`**

Reads visits per month.

**`row[1]`**

Reads monthly spend in thousands.

**Conditional expression**

```python
"NOISE / OUTLIER" if label == -1 else f"Cluster {label}"
```

This is a compact if/else expression:

- If the label is `-1`, display `NOISE / OUTLIER`.
- Otherwise, display the cluster ID.

**Important wording:** The code prints "OUTLIER" as a teaching-friendly description of noise. DBSCAN technically identifies a point as noise under the selected density settings; it does not prove that the record is erroneous or invalid.

### Step 9: Count the number of clusters

```python
cluster_count = len(set(labels)) - (1 if -1 in labels else 0)
```

This line counts the unique cluster IDs while excluding the noise label if it exists.

Break it down:

**`set(labels)`**

Gets the unique labels.

For example:

```text
[0, 0, 1, 1, -1]
```

becomes the set:

```text
{0, 1, -1}
```

**`-1 in labels`**

Checks whether the noise label exists.

**`(1 if -1 in labels else 0)`**

Subtracts one from the number of unique labels only when noise is present.

This avoids counting noise as a cluster.

### Step 10: Count the noise points

```python
noise_count = int(np.sum(labels == -1))
```

Break it down:

**`labels == -1`**

Creates a Boolean array. Each position is `True` when the corresponding observation is noise.

**`np.sum(...)`**

Counts the `True` values because NumPy treats `True` as 1 and `False` as 0 in this calculation.

**`int(...)`**

Converts the result to a standard Python integer.

The program then prints:

```python
print(f"\nClusters found: {cluster_count}")
print(f"Noise points: {noise_count}")
```

### Step 11: Prepare to visualise each cluster

```python
for label in sorted(set(labels)):
    mask = labels == label
```

**`set(labels)`**

Gets the unique cluster labels.

**`sorted(...)`**

Sorts those labels.

**`labels == label`**

Creates a Boolean mask identifying the rows that belong to the current label.

The loop processes each cluster and the noise group separately.

### Step 12: Plot noise points

```python
if label == -1:
    plt.scatter(
        X[mask, 0], X[mask, 1],
        marker="x", s=100, label="Noise"
    )
```

If the current label is `-1`, the selected observations are plotted as noise.

**`plt.scatter(x, y, ...)`**

Creates a scatter plot.

**`X[mask, 0]`**

Selects the visits values for the current group.

**`X[mask, 1]`**

Selects the monthly spend values for the current group.

**`marker="x"`**

Uses an x-shaped marker for noise points.

**`s=100`**

Sets the marker size.

**`label="Noise"`**

Provides the legend name.

The chart uses the original feature values, not the scaled values, so the axes are easier to understand.

### Step 13: Plot ordinary clusters

```python
else:
    plt.scatter(
        X[mask, 0], X[mask, 1],
        s=80, label=f"Cluster {label}"
    )
```

For a regular cluster:

- The points are plotted using the default circular marker.
- `s=80` sets the marker size.
- The legend label includes the cluster ID.

Matplotlib chooses colours for the different scatter calls using its default colour cycle.

### Step 14: Add chart labels and title

```python
plt.xlabel("Visits per month")
plt.ylabel("Monthly spend (thousands)")
plt.title("DBSCAN Customer Clusters")
```

- `plt.xlabel()` labels the horizontal axis.
- `plt.ylabel()` labels the vertical axis.
- `plt.title()` adds the chart title.

### Step 15: Add a legend and grid

```python
plt.legend()
plt.grid(True, alpha=0.3)
```

**`plt.legend()`**

Displays the labels supplied to the scatter calls, such as Cluster 0 and Noise.

**`plt.grid(True, alpha=0.3)`**

Displays grid lines.

`alpha=0.3` makes the grid lines partially transparent.

### Step 16: Adjust layout and save the chart

```python
plt.tight_layout()
plt.savefig("dbscan_clusters.png", dpi=150)
print("\nChart saved as dbscan_clusters.png")
plt.show()
```

**`plt.tight_layout()`**

Adjusts spacing so that chart elements fit more neatly.

**`plt.savefig(...)`**

Saves the figure to `dbscan_clusters.png`.

**`dpi=150`**

Sets the output resolution to 150 dots per inch.

**`plt.show()`**

Attempts to display the chart using the active Matplotlib environment. In a graphical desktop environment, a plot window may appear. In a headless server or some terminal environments, the file may save successfully without an interactive window.

### Step 17: Explain the new-point limitation

```python
print(
    "\nNew-point note: sklearn DBSCAN has no standard predict() method. "
    "DBSCAN is based on the density structure of the fitted dataset."
)
```

This is an important difference from some other clustering algorithms.

Scikit-learn's DBSCAN does not provide a standard `predict()` method for assigning arbitrary new observations to existing clusters.

DBSCAN builds clusters from the density relationships among the fitted observations. A new point could affect the density structure if the clustering were recomputed with that point included.

For a production system, decide explicitly how new observations should be handled. Options include re-running clustering on an updated dataset or implementing a separately designed assignment rule. A nearest-centroid rule would be a different heuristic, not native DBSCAN prediction.

---

## 11. End-to-end flow diagram

```text
          Eight customer records (X)
                     |
                     v
       Visits + monthly spend features
                     |
                     v
              StandardScaler
                     |
                     v
          fit_transform(X)
                     |
                     v
              Scaled data
                     |
                     v
                 DBSCAN
             eps = 0.9
          min_samples = 2
                     |
                     v
          fit_predict(X_scaled)
                     |
                     v
         Examine each point's eps
               neighbourhood
                     |
                     v
           Identify core points
                     |
                     v
       Connect density-reachable points
                     |
             +-------+-------+
             |               |
             v               v
       Dense regions      Not connected
             |               |
             v               v
       Cluster labels       Noise (-1)
             |               |
             +-------+-------+
                     |
                     v
          Print customer assignments
                     |
                     v
        Count clusters and noise points
                     |
                     v
          Plot original feature values
                     |
                     v
           Save dbscan_clusters.png
```

---

## 12. Classroom experiments

Run the program and observe how the labels and chart change.

| Experiment | Parameter change | What to observe |
|---|---|---|
| Original settings | `eps=0.9`, `min_samples=2` | Starting result |
| Smaller neighbourhood | `eps=0.5` | More restrictive neighbourhoods; clusters may split or more points may become noise |
| Larger neighbourhood | `eps=1.5` | More points may become connected; separate groups may merge |
| Higher density requirement | `min_samples=3` | More points are needed to qualify as core points |
| Lower density requirement | `min_samples=1` | Every point qualifies as a core point because its neighbourhood includes itself |

The exact output depends on the scaled data. Do not assume a particular number of clusters or noise points without running the program.

### Experiment 1: Change `eps`

Try:

```python
model = DBSCAN(eps=0.5, min_samples=2)
```

Then try:

```python
model = DBSCAN(eps=1.5, min_samples=2)
```

Ask students:

- Did the number of clusters change?
- Did more points become noise?
- Did two previously separate groups become connected?

### Experiment 2: Change `min_samples`

Try:

```python
model = DBSCAN(eps=0.9, min_samples=3)
```

Compare it with:

```python
model = DBSCAN(eps=0.9, min_samples=2)
```

Ask:

- How many neighbours are required for a core point?
- Did the number of core samples change?
- Did the noise count change?

### Experiment 3: Inspect the unusual customer

The final row is:

```python
[4, 8.5]
```

Ask students:

- Is it close to the first group?
- Is it close to the second group?
- What does DBSCAN label it under the current settings?
- Would changing `eps` change its status?

### Experiment 4: Change the feature scaling

For learning purposes, compare clustering on scaled and unscaled data.

The current program scales the features first. Without scaling, the feature with the larger numerical range may dominate Euclidean distance.

Discuss why `eps` must be reconsidered whenever feature scaling or feature selection changes.

---

## 13. How is DBSCAN different from K-Means?

| K-Means | DBSCAN |
|---|---|
| Requires the number of clusters, K | Does not require the number of clusters in advance |
| Uses centroids | Uses density and neighbourhoods |
| Assigns every training point to a cluster | Can label points as noise (`-1`) |
| Works naturally with compact, roughly spherical groups | Can identify irregularly shaped dense groups |
| Sensitive to outliers because means can be affected | Explicitly identifies observations outside dense regions as noise |
| Requires feature scaling when feature scales differ | Also requires careful scaling when using distance-based neighbourhoods |
| Provides `predict()` for new observations | Scikit-learn DBSCAN has no standard `predict()` method |

---

## 14. Important concepts to revise

| Concept | Simple meaning |
|---|---|
| Unsupervised learning | Finding patterns without supplied target labels |
| Clustering | Grouping similar observations |
| DBSCAN | Density-based clustering algorithm |
| `eps` | Maximum neighbourhood distance |
| `min_samples` | Minimum neighbourhood count for a core point, including itself |
| Core point | Has at least `min_samples` points in its `eps` neighbourhood |
| Border point | Not a core point, but lies within the neighbourhood of a core point |
| Noise point | Not assigned to any cluster |
| Noise label | `-1` in scikit-learn DBSCAN |
| Density-reachable | Can be reached through the algorithm's core-point neighbourhood connections |
| StandardScaler | Scales features using mean and standard deviation |
| `fit_predict()` | Fits DBSCAN and returns training cluster labels |
| `labels_` | Stored cluster labels for the fitted observations |
| `core_sample_indices_` | Indexes of core samples in the fitted input |
| `np.sum()` | Counts Boolean `True` values in this example |
| `np.linalg.norm()` | Calculates vector length, often used for Euclidean distance |
| `plt.scatter()` | Draws a scatter plot |
| `plt.savefig()` | Saves a chart image |
| `predict()` | Not implemented as a standard method by scikit-learn DBSCAN |

---

## 15. Limitations of DBSCAN

### 1. Choosing `eps` can be difficult

A value that is too small can produce many noise points. A value that is too large can join separate groups.

### 2. Results depend on feature scaling

Changing the scaler or selected features changes distances and therefore changes the density neighbourhoods.

### 3. Different clusters may have different densities

A single `eps` and `min_samples` setting may not work well when one cluster is very dense and another is relatively sparse.

### 4. High-dimensional data can be difficult

In high-dimensional feature spaces, distances can become less informative. This can make density-based neighbourhood selection harder.

### 5. Noise does not automatically mean an error

A point labelled `-1` is not necessarily incorrect, fraudulent, or unimportant. It is not density-connected to a cluster under the chosen parameters.

### 6. DBSCAN does not provide a standard `predict()` method

New observations are not automatically assigned to existing DBSCAN clusters through a standard scikit-learn prediction method.

### 7. Small datasets are only demonstrations

Eight records are enough to explain the API and basic ideas, but not enough to establish a reliable customer-segmentation solution.

### 8. Cluster labels are arbitrary

Cluster `0` and cluster `1` are identifiers. Their numeric values do not represent rank, quality, or importance.

---

## 16. Useful improvements for the next level

You can extend this practical gradually:

1. Add more realistic customer records.
2. Experiment with `eps` and `min_samples`.
3. Plot the data before clustering to understand its scale and shape.
4. Investigate a k-distance plot to help select a candidate `eps`.
5. Compare DBSCAN with K-Means and Agglomerative Clustering.
6. Evaluate clustering with suitable measures, such as silhouette score, while interpreting noise carefully.
7. Try other distance metrics when appropriate.
8. Investigate HDBSCAN when clusters have substantially different densities and the library is available.

A k-distance plot can help identify a candidate neighbourhood radius, but it does not guarantee the best `eps`. Parameter selection should also consider domain knowledge and cluster usefulness.

---

## 17. Quick revision: the complete Python workflow

| Python statement | Purpose |
|---|---|
| `np.array(...)` | Stores customer records in a numerical array |
| `StandardScaler()` | Creates a feature scaler |
| `scaler.fit_transform(X)` | Learns scaling statistics and scales the training data |
| `DBSCAN(eps=0.9, min_samples=2)` | Creates a density-based clustering model |
| `model.fit_predict(X_scaled)` | Learns clusters and returns training labels |
| `model.core_sample_indices_` | Displays indexes of core samples |
| `zip(X, labels)` | Pairs customer rows with cluster IDs |
| `enumerate(..., start=1)` | Adds customer numbering to the loop |
| `set(labels)` | Gets unique cluster labels |
| `labels == -1` | Identifies noise points |
| `np.sum(...)` | Counts noise points |
| `plt.scatter(...)` | Draws customer points |
| `plt.xlabel(...)` | Labels the horizontal axis |
| `plt.ylabel(...)` | Labels the vertical axis |
| `plt.legend()` | Displays cluster names |
| `plt.grid(...)` | Adds chart grid lines |
| `plt.tight_layout()` | Adjusts chart spacing |
| `plt.savefig(...)` | Saves the scatter plot image |
| `plt.show()` | Displays the plot when supported |

## Final takeaway

The key lesson is that DBSCAN discovers dense regions in data and can identify observations that do not belong to any sufficiently dense region.

In this practical:

- **NumPy** stores customer feature values.
- **StandardScaler** scales features before distance calculations.
- **DBSCAN** identifies core points, border points, clusters, and noise.
- **`eps`** controls the neighbourhood radius.
- **`min_samples`** controls the density requirement for a core point.
- **`fit_predict()`** discovers clusters and returns labels.
- **`core_sample_indices_`** identifies the core observations.
- **Matplotlib** visualises the groups and noise points.
- **`-1`** represents noise, not a normal cluster.

Unlike K-Means, DBSCAN does not require the number of clusters in advance and can leave isolated observations unassigned as noise.
