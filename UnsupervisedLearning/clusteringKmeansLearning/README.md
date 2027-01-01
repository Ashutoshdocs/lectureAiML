# Clustering with K-Means — Three-Level Learning Project

A beginner-friendly project to understand **what clustering is, why we need it, and how K-Means discovers groups from data**.

We use a small customer-segmentation example. Each customer has two features:

- Store visits per month
- Monthly spend (in thousands)

The dataset contains only **8 customers** so that every row can be inspected during class. This is a teaching dataset, not a real customer analytics model.

---

## 1. Purpose: why do we need clustering?

Imagine a shop has customer transaction summaries but does not already know the customer categories.

The shop may want to discover groups such as:
- Customers who visit less and spend less.
- Customers who visit more and spend more.
- Customers with behaviour somewhere in between.

If we already had labels such as `LOW`, `MEDIUM`, and `HIGH`, we could train a classification model. But here we do not have those labels.

We want the algorithm to discover groups by looking for customers with similar feature values.

This is called **Clustering**.

## 2. What is clustering?

Clustering is an **unsupervised Machine Learning** task. It groups similar data points together based on their features.

- **Unsupervised:** we do not provide a correct answer/label for each training row.
- **Cluster:** a group of data points that are similar according to the algorithm's distance measure.
- **Feature:** a measurable input value, such as visits or monthly spend.
- **Centroid:** the centre/average position of a cluster.
- **Distance:** a numerical measure of how far two points are from one another.

Unlike classification, clustering does not learn to predict a pre-defined label such as SPAM or NOT SPAM. It discovers group assignments.

## 3. Why choose K-Means?

K-Means is one of the most common beginner clustering algorithms.

It works by:
1. Choosing the number of clusters, `K`.
2. Starting with K initial centroids.
3. Assigning every data point to its nearest centroid.
4. Recalculating each centroid as the mean of the points assigned to it.
5. Repeating assignment and centroid updates until the assignments/centroids stop changing or an iteration limit is reached.

The name:
- **K** = number of clusters requested.
- **Means** = each centroid is calculated using the mean of its assigned points.

### Simple analogy

Imagine placing two baskets in a shop. Every customer is assigned to the nearest basket. Then you move each basket to the average position of the customers assigned to it. Repeat until the baskets stop moving significantly.

The baskets represent centroids. The customers represent data points.

---

## 4. Understand the dataset

The feature order in all programs is:

```text
[visits_per_month, monthly_spend_in_thousands]
```

Example row:

```python
[8.0, 9.0]
```

This means the customer visits 8 times per month and spends 9 thousand per month.

We intentionally do **not** create a label array `y`. K-Means discovers group assignments without supplied class labels.

---

## 5. Project structure

```text
clustering_kmeans_learning_project/
|
|-- 01_condition_based.py
|-- 02_manual_kmeans.py
|-- 03_sklearn_kmeans.py
|-- README.md
```

The three programs introduce the problem progressively.

---

# LEVEL 1 — Rule-based segmentation

File: `01_condition_based.py`

Run:

```bash
python 01_condition_based.py
```

This program asks the user for visits and monthly spend, then uses human-written conditions.

Example:

```python
if visits >= 7 and spend >= 8:
    segment = "HIGH ENGAGEMENT"
```

In plain English: if the customer visits at least seven times and spends at least eight thousand, place them in the HIGH ENGAGEMENT segment.

### Is this clustering?

No. This is manual segmentation. A person has already decided the rules and thresholds.

**Teaching point:** Level 1 shows the business problem, but it does not discover groups from data.

---

# LEVEL 2 — Implement K-Means manually

File: `02_manual_kmeans.py`

Run:

```bash
python 02_manual_kmeans.py
```

This program implements the main K-Means steps using basic Python functions and lists.

## Step 1 — Training points

```python
customers = [
    [2.0, 1.5],
    [3.0, 2.0],
    ...
]
```

Each inner list is one customer. The first number is visits per month and the second is monthly spend in thousands.

There are no target labels. The algorithm only receives the feature values.

## Step 2 — Distance calculation

```python
def distance(point_a, point_b):
    return ((point_a[0] - point_b[0]) ** 2 +
            (point_a[1] - point_b[1]) ** 2) ** 0.5
```

This calculates **Euclidean distance** between two points.

For points \(A=(x_1,y_1)\) and \(B=(x_2,y_2)\):

\[
d(A,B)=\sqrt{(x_1-x_2)^2+(y_1-y_2)^2}
\]

A smaller distance means the points are closer in this two-feature space.

## Step 3 — Initial centroids

```python
centers = [
    [2.0, 2.0],
    [8.0, 9.0],
]
```

We manually choose two starting centroids because `K=2`.

These are starting guesses. The algorithm will move them as it learns the group structure.

In this manual teaching version, the starting centres are fixed so the calculations are easy to follow. Scikit-learn can use more sophisticated initialization.

## Step 4 — Assign points to the nearest centroid

```python
def assign_clusters(points, centers):
```

For each customer, this function:
1. Calculates distance to centroid 0.
2. Calculates distance to centroid 1.
3. Finds the smaller distance.
4. Assigns the customer to that centroid's cluster ID.

```python
distances.index(min(distances))
```

- `min()` finds the smallest distance.
- `index()` returns the position of that distance in the list.
- That position is the cluster ID.

## Step 5 — Update centroids

```python
def update_centers(points, assignments, old_centers):
```

For each cluster, the function collects the points assigned to it and calculates the average of each feature.

For example, if a cluster contains these visits values:

```text
2, 3, 4
```

The new visits coordinate of the centroid is:

\[
(2+3+4)/3 = 3
\]

The same calculation is performed for monthly spend.

A centroid is therefore the mean position of the points in its cluster.

If a cluster has no assigned points in this simple implementation, we keep its old centroid.

## Step 6 — Repeat the process

```python
for iteration in range(max_iterations):
```

`range(max_iterations)` repeats the assignment and update steps up to the maximum number of iterations.

The program prints:
- The iteration number.
- Each customer's cluster assignment.
- The updated centroid coordinates.

```python
if updated_centers == centers:
    break
```

If the centres no longer change, the algorithm has converged for this example and the loop stops.

## Step 7 — Assign a new customer

After training, the program asks for a new customer's values. It calculates the distance to each final centroid and assigns the customer to the nearest one.

### Important limitation of Level 2

This is a small educational implementation. It uses:
- Two features.
- Two manually selected initial centroids.
- Euclidean distance.
- Mean-based centroid updates.
- A simple exact-equality convergence check.

Real implementations should handle numerical tolerances, empty clusters, initialization choices, and feature scaling carefully.

---

# LEVEL 3 — Actual K-Means using Scikit-learn

File: `03_sklearn_kmeans.py`

Install:

```bash
python -m pip install numpy scikit-learn
```

Run:

```bash
python 03_sklearn_kmeans.py
```

## Step 1 — Imports

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
```

- `numpy` stores numerical data in arrays.
- `KMeans` is Scikit-learn's clustering algorithm.
- `StandardScaler` standardizes the features.
- `make_pipeline` connects preprocessing and clustering into one workflow.

## Step 2 — Prepare the data

```python
X = np.array([
    [2.0, 1.5],
    ...
])
```

Each row represents a customer:

```text
[visits_per_month, monthly_spend_in_thousands]
```

Notice that we do not supply `y` labels. This is an unsupervised learning example.

## Step 3 — Why use StandardScaler?

```python
StandardScaler()
```

Our features can have different numerical ranges. For example, visits might be between 2 and 9, while spending might be between 1.5 and 10 thousand.

Distance-based algorithms can be dominated by a feature with a larger numerical scale. StandardScaler transforms features using training-set means and standard deviations so they are on comparable scales.

The scaler learns its statistics from the training data and applies the same transformation to new customers.

## Step 4 — Create the pipeline

```python
model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=2, random_state=42, n_init=10)
)
```

A pipeline runs its steps in order:

1. StandardScaler transforms the input features.
2. KMeans discovers two clusters using the scaled values.

Understand the parameters:

| Parameter | Meaning |
|---|---|
| `n_clusters=2` | Ask the algorithm to discover two groups. This is K. |
| `random_state=42` | Make the random initialization repeatable for this demo. |
| `n_init=10` | Run K-Means with 10 initial centroid configurations and keep the best result by inertia. |

K-Means requires us to choose K. It does not automatically know the ideal number of customer groups.

## Step 5 — Train the model

```python
model.fit(X)
```

This is the training step.

Because the object is a pipeline:
1. StandardScaler learns the feature means and standard deviations.
2. It transforms the training data.
3. KMeans initializes centroids.
4. It assigns each customer to the nearest centroid.
5. It updates centroids to the mean position of assigned customers.
6. It repeats until convergence or its stopping limit.

There is no `y` parameter because no correct class labels are supplied.

## Step 6 — Inspect the pipeline components

```python
scaler = model.named_steps["standardscaler"]
kmeans = model.named_steps["kmeans"]
```

`named_steps` lets us access an individual step by its name.

## Step 7 — View training assignments

```python
training_clusters = kmeans.labels_
```

`labels_` contains the cluster ID assigned to each training row.

These IDs are just numbers such as 0 and 1. Cluster 0 is not inherently better or worse than Cluster 1.

## Step 8 — Understand cluster centres

```python
kmeans.cluster_centers_
```

K-Means stores the learned centroids. Since our model uses StandardScaler, these coordinates are in scaled feature space.

```python
original_centers = scaler.inverse_transform(kmeans.cluster_centers_)
```

`inverse_transform()` converts the centres back to the original feature units, so we can explain them as visits per month and monthly spend in thousands.

## Step 9 — Assign a new customer

```python
cluster_id = int(model.predict(new_customer)[0])
```

The pipeline:
1. Scales the new customer's features using the scaler learned during training.
2. Finds the nearest K-Means centroid.
3. Returns its cluster ID.

`predict()` here means assign the new point to an existing cluster. It does not mean supervised classification.

## Step 10 — Understand distances

```python
distances = model.transform(new_customer)[0]
```

For K-Means, `transform()` returns the distance from the input to each cluster centre in the transformed feature space.

The smallest distance identifies the nearest centroid.

---

## 6. What does K-Means optimise?

K-Means tries to minimise the **within-cluster sum of squares**, often called inertia.

In simple terms, it tries to keep points close to the centroid of the cluster they belong to.

\[
Inertia = \sum_{i=1}^{n} \left\|x_i-\mu_{c_i}\right\|^2
\]

Where:
- \(x_i\) is a data point.
- \(\mu_{c_i}\) is the centroid of the cluster assigned to that point.
- The squared distance measures how far the point is from its assigned centroid.

Smaller inertia means points are, overall, closer to their assigned centres. But inertia usually decreases as K increases, so it should not be used alone to choose the number of clusters.

---

## 7. How do we choose K?

K is the number of clusters. We set it before running K-Means.

One common exploratory technique is the **Elbow Method**:
1. Run K-Means with several K values, such as 1, 2, 3, 4, and 5.
2. Record the inertia for each K.
3. Plot K against inertia.
4. Look for a bend or "elbow" where adding more clusters gives diminishing improvement.

The elbow is a judgement aid, not a guaranteed answer. Domain understanding and other validation measures are also useful.

---

## 8. Complete program flow

```text
Start
  |
  v
Import NumPy and Scikit-learn
  |
  v
Prepare feature matrix X (no labels)
  |
  v
Create Pipeline
  |
  +--> StandardScaler
  |
  +--> KMeans (K=2)
  |
  v
Call model.fit(X)
  |
  +--> Scale feature values
  |
  +--> Initialise centroids
  |
  +--> Assign points to nearest centroid
  |
  +--> Recalculate centroids using means
  |
  +--> Repeat until convergence
  |
  v
Trained clustering model
  |
  v
Display training cluster assignments and centres
  |
  v
Ask user for a new customer
  |
  v
Scale new customer using training scaler
  |
  v
Find nearest centroid
  |
  v
Display assigned cluster
  |
  v
End
```

---

## 9. Clustering vs Classification

| Classification | Clustering |
|---|---|
| Supervised learning | Unsupervised learning |
| Training data includes labels | Training data has no supplied class labels |
| Learns to predict known categories | Discovers groups in the data |
| Example: SPAM / NOT SPAM | Example: customer segments |
| Examples: Logistic Regression, Decision Tree, SVM | Examples: K-Means, DBSCAN, Hierarchical Clustering |

The most important difference: classification learns from known answers; clustering discovers structure without known answers.

---

## 10. Important terms

| Term | Simple meaning |
|---|---|
| Clustering | Grouping similar data points |
| Unsupervised learning | Learning without supplied target labels |
| K | Number of clusters requested |
| Centroid | Mean centre of a cluster |
| Euclidean distance | Straight-line distance between points |
| Assignment | Giving a point to its nearest cluster |
| Inertia | Sum of squared distances to assigned centroids |
| Convergence | The algorithm has stopped making meaningful updates |
| `fit()` | Discover clusters from the data |
| `labels_` | Cluster IDs for training rows |
| `cluster_centers_` | Learned centroid coordinates |
| `predict()` | Assign a new point to a cluster |
| `transform()` | Return distances to cluster centres |
| `StandardScaler` | Scale features to comparable ranges |

---

## 11. How does clustering handle noise?

K-Means can be affected by:
- Outliers that pull a centroid away from the main group.
- Incorrect or irrelevant features.
- Features measured on very different scales.
- Poor centroid initialization.
- Choosing an unsuitable K.

K-Means is designed around distance to means. It works best when clusters are reasonably compact and roughly separated. It does not automatically identify every outlier or handle every cluster shape well.

For irregularly shaped clusters or data with many outliers, algorithms such as DBSCAN may be worth exploring.

---

## 12. Classroom experiments

1. Run the manual and Scikit-learn versions and compare their groups.
2. Change `n_clusters=2` to `n_clusters=3`.
3. Try different customer inputs and observe the assigned cluster.
4. Remove StandardScaler temporarily and compare the result.
5. Add one customer with a very large spending value and observe how centroids move.
6. Change `random_state` and compare cluster assignments.
7. Try K values from 1 to 5 and record inertia.

Remember: cluster IDs can be swapped between runs. Compare the actual cluster centres and membership patterns, not just the numeric IDs.

---

## 13. Limitations and responsible use

- Eight rows are for teaching, not business decisions.
- K-Means requires K to be selected in advance.
- Results depend on feature scaling and initialization.
- Outliers can strongly affect means.
- K-Means may not work well for non-spherical or uneven-density clusters.
- Cluster numbers do not automatically have business meaning; interpret them by examining their features.

---

## 14. Final teaching summary

1. Level 1: We manually create customer segments with conditions.
2. Level 2: We implement K-Means manually using distance, assignment, and centroid updates.
3. Level 3: Scikit-learn discovers clusters from data without target labels.
4. K is the number of groups we ask the algorithm to find.
5. A centroid is the mean position of points in a cluster.
6. K-Means repeatedly assigns points and updates centroids.
7. Scaling matters because K-Means uses distance.
8. Clustering discovers groups; it does not know what business names those groups should have.
