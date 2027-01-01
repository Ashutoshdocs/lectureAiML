# Level 3: K-Means Clustering with Scikit-learn

A beginner-friendly teaching guide for the Python program `03_sklearn_kmeans.py`.

This practical uses **K-Means**, an unsupervised machine-learning algorithm, to group customers based on two features:

- Visits per month.
- Monthly spend (in thousands).

Unlike classification, we do not provide PASS/FAIL or SPAM/NOT SPAM labels. The algorithm discovers groups from similarities in the input data.

---

## 1. What will we build?

We will provide eight customer examples. Each customer is represented by two numerical values:

| Customer | Visits per month | Monthly spend (thousands) |
|---:|---:|---:|
| 1 | 2.0 | 1.5 |
| 2 | 3.0 | 2.0 |
| 3 | 2.5 | 3.0 |
| 4 | 7.0 | 8.0 |
| 5 | 8.0 | 9.0 |
| 6 | 9.0 | 10.0 |
| 7 | 6.0 | 7.0 |
| 8 | 4.0 | 3.5 |

The program asks K-Means to find two groups (`n_clusters=2`).

The algorithm learns two cluster centers, assigns each training customer to the nearest center, and then assigns a new customer to one of the learned clusters.

> **Important:** The dataset is deliberately tiny and designed for teaching. The cluster numbers do not automatically mean "high value" or "low value". We must inspect the cluster centers and business context before assigning meanings to the groups.

## 2. Requirements and execution

### Install the libraries

```bash
python -m pip install numpy scikit-learn
```

### Run the program

Save the supplied Python code as:

```text
03_sklearn_kmeans.py
```

Run:

```bash
python 03_sklearn_kmeans.py
```

The program will display the training customer assignments and cluster centers, then ask for a new customer's visits and monthly spend.

---

## 3. What is clustering?

Clustering is a machine-learning technique that groups similar data points together.

Imagine a shop has information about its customers. It wants to understand whether customers naturally form groups based on:

- How often they visit.
- How much they spend.

Instead of telling the computer which customer belongs to which group, we provide the feature values and ask the algorithm to discover groups.

For example, the algorithm may find:

- Customers who visit less often and spend less.
- Customers who visit more often and spend more.

These are possible interpretations of the discovered groups, not labels supplied to the model.

### Supervised learning versus unsupervised learning

| Supervised learning | Unsupervised learning |
|---|---|
| Training data includes input features and correct labels | Training data includes features but no target labels |
| Learns to predict a known target | Looks for structure or patterns in the data |
| Examples: classification and regression | Examples: clustering and dimensionality reduction |
| Uses `X` and usually `y` during training | Uses `X` without a target `y` |

In this program:

- `X` contains customer features.
- There is no `y` array.
- K-Means discovers the clusters.

---

## 4. What is K-Means?

K-Means is an unsupervised clustering algorithm. It divides data points into a chosen number of groups, called **clusters**.

The letter `K` represents the number of clusters we want.

For example:

```python
KMeans(n_clusters=2)
```

means:

> Find two clusters in the data.

The algorithm represents each cluster using a center point called a **centroid**.

A centroid is the mean position of the points assigned to that cluster.

### A simple analogy

Imagine placing eight customers on a chart:

- Horizontal axis: visits per month.
- Vertical axis: monthly spend.

K-Means tries to position two centers so that each customer is assigned to the closest center, while keeping customers within each cluster as close to their center as possible.

<pre>
Monthly spend
     |
  10 |                         C5
   9 |                    C4
   8 |               C3
   7 |            C7
   6 |
   5 |
   4 |       C8
   3 |   C3? 
   2 |       C2
   1 | C1
     +-------------------------------- Visits
       2    3    4    5    6    7    8    9
</pre>

The sketch is only an intuition aid, not a plotted output. The actual customer coordinates are the values in the dataset.

---

## 5. How does K-Means work?

K-Means repeatedly performs two main operations:

1. **Assignment step:** Assign each data point to the nearest centroid.
2. **Update step:** Recalculate each centroid as the mean of the points assigned to it.

These steps repeat until the assignments or centroid positions stop changing significantly, or the configured iteration limit is reached.

### Step 1: Choose K

We choose:

```python
n_clusters=2
```

The algorithm must find two clusters.

K-Means does not automatically know that two clusters are the correct business answer. We choose K, often by testing several values and evaluating the results.

### Step 2: Initialise the centroids

K-Means starts with initial centroid positions.

Different starting positions can lead to different results. This is why the script sets a random seed and requests multiple initialisations.

### Step 3: Calculate distances

For each customer, K-Means calculates the distance to each centroid.

For two features, Euclidean distance is:

$$
d(P,C)=\sqrt{(x_1-c_1)^2+(x_2-c_2)^2}
$$

Where:

- \(P\) is a customer data point.
- \(C\) is a cluster centroid.
- \(x_1\) is the customer's visits per month.
- \(x_2\) is the customer's monthly spend.
- \(c_1\) and \(c_2\) are the centroid coordinates.

The point is assigned to the nearest centroid.

### Step 4: Recalculate each centroid

For each cluster, calculate the average of every feature among the points assigned to it.

For a cluster containing \(m\) points, the centroid is:

$$
\mu = \frac{1}{m}\sum_{i=1}^{m}x_i
$$

For two features:

$$
\mu_1=\frac{x_{11}+x_{21}+\cdots+x_{m1}}{m}
$$

$$
\mu_2=\frac{x_{12}+x_{22}+\cdots+x_{m2}}{m}
$$

The centroid is the mean visits value and mean spend value of its assigned customers.

### Step 5: Repeat

The algorithm repeats the assignment and update steps until it converges or reaches its iteration limit.

The objective is to minimise the total within-cluster sum of squared distances:

$$
\text{Inertia} =
\sum_{j=1}^{K}
\sum_{x_i \in C_j}
\|x_i-\mu_j\|^2
$$

Where:

- \(K\) is the number of clusters.
- \(C_j\) is cluster \(j\).
- \(x_i\) is a data point in that cluster.
- \(\mu_j\) is that cluster's centroid.
- \(\|\cdot\|^2\) is squared Euclidean distance.

In simple terms, K-Means tries to keep each customer reasonably close to the center of their assigned group.

---

## 6. Why do we use StandardScaler?

The two input features have different meanings and may have different ranges:

- Visits per month.
- Monthly spend in thousands.

K-Means uses distances. A feature with a much larger numerical scale can dominate the distance calculation.

For example, imagine one feature ranges from 1 to 10 and another ranges from 1,000 to 10,000. The second feature may dominate Euclidean distance simply because its numbers are larger.

To reduce this scale problem, the program uses:

```python
StandardScaler()
```

StandardScaler transforms each feature so that it has approximately:

- Mean = 0.
- Standard deviation = 1.

The standardisation formula is:

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- \(x\) = original feature value.
- \(\mu\) = mean of that feature in the training data.
- \(\sigma\) = standard deviation of that feature.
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

**Important:** StandardScaler does not make every feature identical or remove all outliers. It changes the scale using the training data's mean and standard deviation.

The pipeline ensures that new customers are transformed using the same scaler learned from the training customers.

---

## 7. Understand the Python program step by step

### Step 1: Import the required libraries

```python
import numpy as np
from sklearn.cluster import KMeans
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
```

**`numpy`**

- Provides numerical arrays and mathematical operations.
- We use it to store customer data and create the new-customer input.

**`KMeans`**

- Implements the K-Means clustering algorithm.
- Learns cluster centers and assigns data points to clusters.

**`make_pipeline`**

- Connects multiple processing and modelling steps.
- Here it connects StandardScaler and KMeans.

**`StandardScaler`**

- Standardises the input features.
- Helps prevent features with larger numerical scales from dominating distance calculations.

### Step 2: Create the customer dataset

```python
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
```

Each row represents one customer.

Each row contains two features in this order:

```text
[visits_per_month, monthly_spend_in_thousands]
```

For example:

```python
[2.0, 1.5]
```

means:

- 2 visits per month.
- 1.5 thousand in monthly spend.

`np.array()` converts the list of customer rows into a NumPy array.

The variable is named `X` because it contains input features.

Notice that there is no labels array such as:

```python
y = [...]
```

That is because this is an unsupervised learning problem.

### Step 3: Create the pipeline

```python
model = make_pipeline(
    StandardScaler(),
    KMeans(n_clusters=2, random_state=42, n_init=10)
)
```

This creates a pipeline with two steps.

**First step: `StandardScaler()`**

Learns the mean and standard deviation of each feature during training and uses them to scale the data.

**Second step: `KMeans(...)`**

Finds two clusters using the scaled feature values.

Understand the K-Means arguments:

**`n_clusters=2`**

Requests two clusters.

**`random_state=42`**

Sets a fixed random seed for reproducibility. It helps make the initialisation process repeatable when the data and software environment are unchanged.

The value `42` is not a special mathematical value. Another fixed integer can also be used.

**`n_init=10`**

Runs the K-Means algorithm using ten different centroid initialisations and keeps the result with the lowest inertia.

Multiple initialisations reduce the chance of relying on one poor starting position.

### Step 4: Train the clustering model

```python
model.fit(X)
```

`fit()` trains the pipeline.

The pipeline performs the following actions:

1. StandardScaler calculates the mean and standard deviation of each feature.
2. It transforms the customer data into scaled values.
3. K-Means searches for two clusters in the scaled data.
4. It calculates and updates the centroids.
5. It stores the final cluster assignments and centers.

There is no label array passed to `fit()`.

For supervised learning, we often see:

```python
model.fit(X, y)
```

For this unsupervised clustering practical, we use:

```python
model.fit(X)
```

In simple terms:

> Find groups in these customer records without being told the correct group for each customer.

### Step 5: Access the pipeline components

```python
scaler = model.named_steps["standardscaler"]
kmeans = model.named_steps["kmeans"]
```

`named_steps` lets us access individual components inside the pipeline.

The generated step names are:

- `"standardscaler"` — the StandardScaler object.
- `"kmeans"` — the KMeans object.

We store them in separate variables so that we can inspect the scaler and clustering results.

### Step 6: Display the number of clusters

```python
print("K-MEANS CUSTOMER CLUSTERING")
print("Number of clusters:", kmeans.n_clusters)
```

- `print()` displays text.
- `kmeans.n_clusters` gives the configured number of clusters.
- In this practical, the value is `2`.

### Step 7: Get the training cluster assignments

```python
training_clusters = kmeans.labels_
```

`labels_` contains the cluster ID assigned to each training row.

This is different from supervised-learning labels:

- Supervised labels are provided by us as the correct answers.
- K-Means cluster IDs are generated by the algorithm.

For example, the assignments might contain values such as:

```text
[1, 1, 1, 0, 0, 0, 0, 1]
```

The exact cluster numbers are not meaningful by themselves. Cluster `0` is not inherently better or worse than cluster `1`.

### Step 8: Print each customer's cluster

```python
for customer_number, (customer, cluster_id) in enumerate(
    zip(X, training_clusters), start=1
):
    print(
        f"Customer {customer_number}: visits={customer[0]:.1f}, "
        f"spend={customer[1]:.1f} -> Cluster {cluster_id}"
    )
```

Break it down:

**`zip(X, training_clusters)`**

Combines each customer row with its assigned cluster ID.

Conceptually:

```text
Customer row 1 + its cluster ID
Customer row 2 + its cluster ID
Customer row 3 + its cluster ID
...
```

**`enumerate(..., start=1)`**

Adds a customer number to each pair.

`start=1` makes the displayed numbering begin at Customer 1 instead of Customer 0.

**`customer[0]`**

Reads the first feature: visits per month.

**`customer[1]`**

Reads the second feature: monthly spend.

**`:.1f`**

Formats a number to one digit after the decimal point.

**`cluster_id`**

Displays the cluster assigned by K-Means.

### Step 9: Understand why cluster centers need inverse transformation

```python
original_centers = scaler.inverse_transform(kmeans.cluster_centers_)
```

This is an important teaching point.

K-Means was trained on scaled data. Therefore:

```python
kmeans.cluster_centers_
```

contains centroid coordinates in the scaled feature space.

Those values are not directly expressed as visits per month or spend in thousands.

`inverse_transform()` converts the centers back to the original feature units using the scaler's learned statistics.

The formula reverses standardisation:

$$
x = z\sigma+\mu
$$

Now the center coordinates can be interpreted in the original units.

### Step 10: Display the cluster centers

```python
print("\nCluster centers in original units:")
for cluster_id, center in enumerate(original_centers):
    print(
        f"Cluster {cluster_id}: visits={center[0]:.2f}, "
        f"monthly spend={center[1]:.2f} thousand"
    )
```

`enumerate(original_centers)` provides:

- The cluster ID.
- The corresponding centroid.

For each center:

- `center[0]` is the average visits per month for that cluster.
- `center[1]` is the average monthly spend in thousands for that cluster.

`:.2f` formats the values to two decimal places.

The centers help us understand the groups. For example, one center may represent customers with lower average visits and spending than another center.

Do not assign business names to clusters based only on their numeric IDs. Interpret the centers and the data first.

### Step 11: Ask for a new customer's visits

```python
visits = float(input("\nNew customer - visits per month: "))
```

- `input()` reads the value typed by the user.
- `float()` converts the entered text into a decimal number.
- The result is stored in `visits`.

### Step 12: Ask for monthly spend

```python
spend = float(input("New customer - monthly spend (in thousands): "))
```

This reads the customer's monthly spend and converts it into a floating-point number.

The input should be in the same units used in the training data.

For example, if the training data stores spend in thousands, enter `5.5` to represent 5.5 thousand, not `5500`.

### Step 13: Create a two-dimensional input array

```python
new_customer = np.array([[visits, spend]])
```

The new customer has two feature values.

The double square brackets create a two-dimensional array with:

- One row.
- Two columns.

Scikit-learn expects input features in a two-dimensional shape:

```text
(number of customers, number of features)
```

Here the shape is `(1, 2)`.

### Step 14: Assign the new customer to a cluster

```python
cluster_id = int(model.predict(new_customer)[0])
print("\nAssigned cluster:", cluster_id)
```

`model.predict(new_customer)` sends the new customer through the pipeline:

1. StandardScaler applies the scaling learned during training.
2. K-Means calculates distances to the learned centroids.
3. It returns the nearest cluster ID.

`[0]` selects the prediction for the one customer.

`int()` converts it to a standard Python integer.

The program then displays the assigned cluster.

### Step 15: Calculate the distance to each cluster center

```python
distances = model.transform(new_customer)[0]
```

`transform()` returns the distance from the new customer to each learned cluster center.

Because this is a pipeline, the new customer is scaled first. The distances are therefore measured in the **scaled feature space**.

With two clusters, there are two distances.

The smaller distance corresponds to the nearest centroid and therefore the assigned cluster.

### Step 16: Display the distances

```python
print("Distance to each cluster center (scaled feature space):")
for number, value in enumerate(distances):
    print(f"Cluster {number}: {value:.3f}")
```

- `enumerate(distances)` provides the cluster number and its distance.
- `:.3f` displays three digits after the decimal point.

The distance values are not probabilities. A distance of `0.5` does not mean a 50% probability of belonging to a cluster.

### Step 17: Display the teaching points

```python
print("\nTeaching point:")
print("K-Means discovers groups from feature values without needing class labels.")
print("Cluster IDs are arbitrary and may change if data or initialization changes.")
```

These messages reinforce two important ideas:

1. K-Means is unsupervised: it discovers groups without supplied class labels.
2. Cluster IDs are arbitrary identifiers, not meaningful category names.

---

## 8. End-to-end flow diagram

```text
       Customer feature data (X)
                  |
                  v
       visits + monthly spend
                  |
                  v
          make_pipeline()
                  |
                  v
           StandardScaler
                  |
                  v
         Scale both features
                  |
                  v
               KMeans
          n_clusters = 2
                  |
                  v
             model.fit(X)
                  |
                  v
       Initialise two centroids
                  |
                  v
       Calculate customer distances
                  |
                  v
       Assign each customer to nearest
                 centroid
                  |
                  v
       Recalculate centroid averages
                  |
                  v
          Repeat until convergence
                  |
                  v
        Trained clustering model
                  |
          +-------+--------+
          |                |
          v                v
  Inspect training      Enter new
  assignments           customer
          |                |
          |                v
          |         Pipeline scales input
          |                |
          |                v
          |        Find nearest centroid
          |                |
          |                v
          |        Predict cluster ID
          |                |
          +-------+--------+
                  |
                  v
       Interpret groups using centers
```

---

## 9. Classroom experiments

Run the program several times and enter different customer values.

| Visits per month | Spend (thousands) | Experiment |
|---:|---:|---|
| 2 | 1.5 | Similar to one of the low-value training examples |
| 8 | 9 | Similar to one of the higher-value training examples |
| 5 | 5 | Try a customer between the two apparent groups |
| 10 | 11 | Try a customer beyond the training examples |
| 3 | 8 | Try a customer with mixed feature values |

The exact cluster ID depends on the learned centroid numbering. Compare the distances and centers instead of assuming that cluster `0` always represents a particular customer type.

### Experiment 1: Enter a customer similar to the first group

Try:

```text
Visits per month: 2
Monthly spend: 1.5
```

Ask students:

- Which centroid is closer?
- What cluster ID was assigned?
- What are the two distances?

### Experiment 2: Enter a customer similar to the second group

Try:

```text
Visits per month: 8
Monthly spend: 9
```

Compare the distances with Experiment 1.

### Experiment 3: Enter a customer between the groups

Try:

```text
Visits per month: 5
Monthly spend: 5
```

Discuss why the nearest-centroid rule assigns the customer to one group even when the customer may not be a very strong fit for either group.

### Experiment 4: Change the number of clusters

In the code, change:

```python
KMeans(n_clusters=2, random_state=42, n_init=10)
```

to:

```python
KMeans(n_clusters=3, random_state=42, n_init=10)
```

Run the program again.

Ask students:

- What changed in the assignments?
- How many centroids are displayed?
- Does three clusters automatically mean a better business result?

The answer to the last question is no. The number of clusters must be evaluated.

---

## 10. Important concepts to revise

| Concept | Simple meaning |
|---|---|
| Unsupervised learning | Learning patterns without supplied target labels |
| Clustering | Grouping similar data points |
| K | Number of clusters requested |
| Centroid | Mean center of a cluster |
| Euclidean distance | Straight-line distance between two points |
| Assignment step | Assign each point to its nearest centroid |
| Update step | Recalculate each centroid using the assigned points |
| Inertia | Sum of squared distances from points to their assigned centers |
| StandardScaler | Scales features using their mean and standard deviation |
| Pipeline | Connects preprocessing and model steps |
| `fit()` | Learns the scaling parameters and cluster structure |
| `labels_` | Cluster assignments for the training rows |
| `cluster_centers_` | Learned centroid coordinates |
| `inverse_transform()` | Converts scaled values back to original units |
| `predict()` | Assigns new points to the nearest learned cluster |
| `transform()` | Returns distances from points to each cluster center |
| `random_state` | Makes random initialisation reproducible |
| `n_init` | Number of centroid initialisations tried |

---

## 11. How do we choose the number of clusters?

The value of K is an important modelling decision.

This program uses:

```python
n_clusters=2
```

because we want to demonstrate two groups. In a real problem, we may not know the correct number in advance.

### The Elbow Method

One common approach is to run K-Means for several K values and record the inertia for each one.

As K increases, inertia generally decreases because more centroids can represent the data more closely.

We can plot:

- X-axis: number of clusters, K.
- Y-axis: inertia.

The curve may have a bend resembling an elbow. The bend can suggest a useful K, but it is not a guaranteed answer.

### Silhouette Score

Another evaluation method is the silhouette score. It considers how close a point is to its own cluster compared with other clusters.

Its value ranges from -1 to 1:

- Close to 1: the point is generally well matched to its own cluster.
- Around 0: the point may lie between clusters.
- Below 0: the point may be closer to another cluster.

The score should be interpreted alongside the business problem and visual inspection where possible.

---

## 12. Limitations of K-Means

### 1. We must choose K

K-Means requires the number of clusters to be supplied before training.

### 2. Results depend on initialisation

Different initial centroids can lead to different solutions. `n_init=10` tries multiple initialisations, and `random_state=42` makes the random process repeatable.

### 3. Sensitive to feature scaling

Features with larger numerical ranges can dominate distance calculations. StandardScaler helps address this.

### 4. Sensitive to outliers

An extreme data point can pull a centroid away from the main group because centroids are calculated using means.

### 5. Works best for certain cluster shapes

K-Means works particularly naturally for compact, roughly spherical groups. It may perform poorly when clusters have complex shapes, very different densities, or very different sizes.

### 6. Cluster IDs do not have business meaning

Cluster `0` is not inherently "good", "bad", "premium", or "low value". We must inspect the cluster centers and the records assigned to each group.

### 7. Tiny datasets are not reliable business evidence

Eight customers are enough to demonstrate the code, but not enough to make dependable customer-segmentation decisions.

### 8. A nearest cluster does not mean a strong match

K-Means assigns a point to its nearest centroid even if it is far away from every centroid. Always inspect distances and the data range.

---

## 13. Useful improvements for the next level

You can extend this practical gradually:

1. Add more realistic customer records.
2. Plot the customers and centroids using Matplotlib.
3. Compare K values using the Elbow Method.
4. Calculate silhouette scores.
5. Compare StandardScaler with other scaling approaches.
6. Test the impact of outliers.
7. Add more customer features, such as average order value or months since last visit.
8. Save the trained pipeline and reuse it for new customers.

When adding features, consider whether each feature is meaningful and whether it should be scaled. More features do not automatically produce better clusters.

---

## 14. Quick revision: the complete Python workflow

| Python statement | Purpose |
|---|---|
| `np.array(...)` | Stores customer records in a numerical array |
| `StandardScaler()` | Standardises the features |
| `KMeans(n_clusters=2, ...)` | Creates a two-cluster model |
| `make_pipeline(...)` | Connects scaling and clustering |
| `model.fit(X)` | Learns clusters from the customer features |
| `model.named_steps[...]` | Retrieves a pipeline component |
| `kmeans.labels_` | Reads training-row cluster assignments |
| `kmeans.cluster_centers_` | Reads centroids in scaled coordinates |
| `scaler.inverse_transform(...)` | Converts centroids back to original units |
| `enumerate(...)` | Adds an index while looping |
| `zip(...)` | Combines customer rows with their cluster IDs |
| `model.predict(new_customer)` | Assigns a new customer to a cluster |
| `model.transform(new_customer)` | Calculates distances to all centroids |
| `float(input(...))` | Reads a decimal number from the terminal |

## Final takeaway

The key lesson is that K-Means discovers groups from numerical features without needing pre-existing class labels.

In this practical:

- **NumPy** stores the customer feature data.
- **StandardScaler** scales the features so that distance calculations are more balanced.
- **KMeans** discovers clusters and their centroids.
- **Pipeline** connects scaling and clustering.
- **fit()** learns the groups.
- **labels_** shows the training assignments.
- **inverse_transform()** makes the cluster centers understandable in original units.
- **predict()** assigns a new customer to the nearest cluster.
- **transform()** shows the distances to all cluster centers.

Unlike classification, the model does not learn a supplied answer such as SPAM or NOT SPAM. It discovers groups based on similarity in the feature values.
