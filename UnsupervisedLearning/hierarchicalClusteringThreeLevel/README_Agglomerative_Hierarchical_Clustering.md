# Level 3: Agglomerative Hierarchical Clustering with Scikit-learn

A beginner-friendly teaching guide for the Python program `03_sklearn_hierarchical.py`.

This practical uses **Agglomerative Hierarchical Clustering** to group customers based on two numerical features:

- Visits per month.
- Monthly spend (in thousands).

The program does not receive target labels. It discovers groups from the customer data and creates a **dendrogram** to visualise how individual customers and clusters are progressively merged.

---

## 1. What will we build?

We provide eight customer records:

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

The algorithm groups customers based on similarity in their feature values.

The script asks for two final clusters using:

```python
AgglomerativeClustering(
    n_clusters=2,
    linkage="ward"
)
```

It also creates an image file:

```text
hierarchical_dendrogram.png
```

The dendrogram shows the hierarchy of merges.

> **Important:** This is a tiny teaching dataset, not a reliable customer-segmentation study. The cluster IDs are arbitrary. Interpret groups using the actual customer records and cluster averages, not the numeric ID alone.

## 2. Requirements and execution

### Install the libraries

```bash
python -m pip install numpy scikit-learn scipy matplotlib
```

### Run the program

Save the supplied code as:

```text
03_sklearn_hierarchical.py
```

Run:

```bash
python 03_sklearn_hierarchical.py
```

The program prints the customer assignments and cluster averages, saves the dendrogram image, and then asks for a new customer's visits and monthly spend.

The dendrogram is saved in the current working directory as `hierarchical_dendrogram.png`.

---

## 3. What is clustering?

Clustering is an unsupervised machine-learning technique that groups similar data points.

Imagine a business wants to understand its customers using:

- How often they visit.
- How much they spend.

Instead of providing a correct group for each customer, we provide the customer features and let the algorithm identify structure in the data.

Possible groups might include customers who visit and spend less, and customers who visit and spend more. These are interpretations to make after examining the results; they are not labels supplied during training.

### Supervised versus unsupervised learning

| Supervised learning | Unsupervised learning |
|---|---|
| Training examples include features and known target labels | Training examples contain features but no target labels |
| Learns to predict a known answer | Finds patterns or structure |
| Examples: classification and regression | Examples: clustering and dimensionality reduction |
| Often trains with `fit(X, y)` | Often trains with `fit(X)` |

In this practical:

- `X` contains the customer features.
- There is no target array `y`.
- The clustering algorithm discovers the groups.

---

## 4. What is hierarchical clustering?

Hierarchical clustering builds a hierarchy of groups.

Instead of only producing a final list of clusters, it represents how data points or groups are related at different levels.

There are two major approaches:

### Agglomerative clustering — bottom-up

- Starts with every data point as its own individual cluster.
- Finds the closest clusters.
- Merges them.
- Repeats until the required number of clusters is reached, or until all points are merged.

### Divisive clustering — top-down

- Starts with all data points in one large cluster.
- Splits the cluster into smaller groups.
- Continues splitting into smaller groups.

This practical uses **Agglomerative Clustering**, the bottom-up approach.

### A simple example

Suppose there are four customers: A, B, C and D.

Initially:

```text
A    B    C    D
```

Imagine A and B are the most similar. They are merged:

```text
(A, B)    C    D
```

Next, imagine C and D are merged:

```text
(A, B)    (C, D)
```

Finally, those two groups can be merged into one:

```text
((A, B), (C, D))
```

The order and distance of these merges form a hierarchy.

The actual merge order is calculated from the data and linkage method, not manually specified.

---

## 5. What is a dendrogram?

A **dendrogram** is a tree-shaped diagram that displays the hierarchical merging process.

It helps answer questions such as:

- Which individual data points are most similar?
- Which customers merge into a group first?
- At what distance do two groups merge?
- What might happen if we cut the hierarchy at a different height?

A typical dendrogram has:

- Leaves at the bottom, representing individual observations.
- Branches showing which observations or groups are merged.
- Vertical merge heights representing the linkage distance at which merges occur.

<pre>
          ┌───────────────────┐
          │                   │
      ┌───┴───┐           ┌───┴───┐
      │       │           │       │
   Customer  Customer  Customer  Customer
      1        2          3        4
</pre>

This is a conceptual illustration only. The real dendrogram is generated by the program and contains all eight customers.

### How to read the dendrogram

- Two leaves that join at a low height are merged at a relatively small linkage distance.
- Groups that join at a high height are merged at a larger linkage distance.
- A horizontal cut across the dendrogram can produce a chosen number of groups.

The dendrogram does not directly display business labels such as "premium customer". It displays the mathematical merge hierarchy.

---

## 6. How does Agglomerative Clustering work?

The algorithm follows a bottom-up process.

### Step 1: Start with individual clusters

For eight customers, the initial state contains eight clusters:

```text
{Customer 1}
{Customer 2}
{Customer 3}
{Customer 4}
{Customer 5}
{Customer 6}
{Customer 7}
{Customer 8}
```

### Step 2: Calculate distances between clusters

The algorithm evaluates how close clusters are.

When every cluster contains one point, the distance is based on the distance between those points. After clusters are merged, the linkage method determines how the distance between larger clusters is calculated.

### Step 3: Merge the closest clusters

The algorithm merges the pair of clusters selected by the linkage rule.

### Step 4: Recalculate distances

After a merge, the distances between the new cluster and the remaining clusters are updated according to the chosen linkage method.

### Step 5: Repeat

The process continues until the requested number of clusters remains.

In this program, the requested number is two.

---

## 7. What is linkage?

A linkage method defines how the distance between two clusters is calculated.

Common linkage methods include:

| Linkage | How it measures distance | General behaviour |
|---|---|---|
| `single` | Minimum distance between any pair of points in two clusters | Can create long, chain-like clusters |
| `complete` | Maximum distance between any pair of points in two clusters | Tends to create compact clusters |
| `average` | Average pairwise distance between points in two clusters | Uses average separation |
| `ward` | Increase in within-cluster variance caused by a merge | Tends to form compact, low-variance groups |

This practical uses:

```python
linkage="ward"
```

### What does Ward linkage mean?

Ward linkage selects merges that produce the smallest increase in within-cluster sum of squares.

In simple language:

> Merge the two clusters that cause the smallest increase in the total variation within the groups.

A simplified objective is based on the increase in within-cluster sum of squares when clusters \(A\) and \(B\) are merged:

$$
\Delta(A,B) =
\frac{|A||B|}{|A|+|B|}
\|\mu_A-\mu_B\|^2
$$

Where:

- \(|A|\) is the number of points in cluster A.
- \(|B|\) is the number of points in cluster B.
- \(\mu_A\) is the mean vector of cluster A.
- \(\mu_B\) is the mean vector of cluster B.
- \(\|\mu_A-\mu_B\|^2\) is the squared Euclidean distance between the cluster means.

Ward linkage chooses the merge with the smallest increase in within-cluster variation.

Ward linkage is used with Euclidean distance. In SciPy, the `ward` method follows this requirement; in scikit-learn, Ward linkage is likewise associated with Euclidean geometry.

---

## 8. Why do we use StandardScaler?

The two features have different meanings and may have different numerical ranges:

- Visits per month.
- Monthly spend in thousands.

Distance-based clustering can be affected when one feature has much larger numerical values than another.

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

- \(x\) = original value.
- \(\mu\) = feature mean.
- \(\sigma\) = feature standard deviation.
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

StandardScaler learns the mean and standard deviation from the training data. The same fitted scaler must be used to transform new customer data.

**Important:** Scaling does not remove outliers or guarantee that the features are equally important to the business. It only changes their numerical scale.

---

## 9. Understand the Python program step by step

### Step 1: Import the required libraries

```python
import numpy as np
import matplotlib.pyplot as plt
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import AgglomerativeClustering
from sklearn.preprocessing import StandardScaler
```

**`numpy`**

- Provides numerical arrays and mathematical operations.
- Used to store customer records and perform calculations.

**`matplotlib.pyplot`**

- Provides plotting functions.
- Used to create and save the dendrogram figure.

**`dendrogram` from SciPy**

- Draws a dendrogram from a hierarchical linkage matrix.

**`linkage` from SciPy**

- Calculates the hierarchical merge structure.
- Returns a matrix describing the sequence of merges and their distances.

**`AgglomerativeClustering`**

- Implements agglomerative hierarchical clustering in scikit-learn.
- Groups the training observations without target labels.

**`StandardScaler`**

- Scales the features using their means and standard deviations.
- Helps prevent a feature's numerical range from dominating distance calculations.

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

The feature order is:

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

`np.array()` converts the list of rows into a NumPy array.

The variable is named `X` because it contains input features.

There is no `y` array because this is unsupervised learning.

### Step 3: Create a StandardScaler object

```python
scaler = StandardScaler()
```

This creates a scaler object.

At this point, the scaler has not learned the dataset's mean and standard deviation. That happens when we call `fit()` or `fit_transform()`.

### Step 4: Scale the customer data

```python
X_scaled = scaler.fit_transform(X)
```

`fit_transform()` combines two operations:

**`fit(X)`**

- Calculates the mean of each feature.
- Calculates the standard deviation of each feature.
- Stores these statistics inside the scaler.

**`transform(X)`**

- Uses the learned statistics to standardise the values.

The result is stored in `X_scaled`.

The original `X` is unchanged. It remains available for printing values in their original units.

### Step 5: Create the Agglomerative Clustering model

```python
model = AgglomerativeClustering(
    n_clusters=2,
    linkage="ward"
)
```

This creates the clustering model.

**`n_clusters=2`**

Requests two final clusters.

**`linkage="ward"`**

Uses Ward linkage to decide which clusters to merge.

The model starts with one cluster per observation and repeatedly merges clusters until two remain.

### Step 6: Fit the model and obtain cluster IDs

```python
cluster_labels = model.fit_predict(X_scaled)
```

`fit_predict()` performs two operations:

1. `fit()` builds the hierarchical clustering from the scaled observations.
2. `predict()` is not being called here. Instead, `fit_predict()` returns the cluster assignments for the observations used to build the hierarchy.

The result is an array containing one cluster ID for every training customer.

For example, it may look conceptually like:

```text
[1, 1, 1, 0, 0, 0, 0, 1]
```

The actual cluster numbering is generated by the algorithm and should be read from the program's output.

**Important:** `fit_predict()` does not mean this model can predict arbitrary future observations. Scikit-learn's `AgglomerativeClustering` does not provide a standard `predict()` method for assigning new samples.

### Step 7: Display the model configuration

```python
print("HIERARCHICAL CLUSTERING - AGGLOMERATIVE")
print("Number of clusters requested:", model.n_clusters)
print("Linkage method:", model.linkage)
```

- `print()` displays text.
- `model.n_clusters` displays the requested number of final clusters.
- `model.linkage` displays the linkage method.

The expected configuration is two clusters using Ward linkage.

### Step 8: Display each customer's cluster

```python
for customer_number, (customer, cluster_id) in enumerate(
    zip(X, cluster_labels), start=1
):
    print(
        f"Customer {customer_number}: visits={customer[0]:.1f}, "
        f"spend={customer[1]:.1f} -> Cluster {cluster_id}"
    )
```

Break it down:

**`zip(X, cluster_labels)`**

Pairs each original customer row with the cluster ID assigned to that row.

**`enumerate(..., start=1)`**

Adds a customer number beginning at 1.

**`customer[0]`**

Reads visits per month.

**`customer[1]`**

Reads monthly spend in thousands.

**`:.1f`**

Formats the values to one digit after the decimal point.

The output shows the original customer values and the cluster discovered by the algorithm.

### Step 9: Calculate cluster averages in original units

```python
for cluster_id in sorted(set(cluster_labels)):
    members = X[cluster_labels == cluster_id]
    average_visits = members[:, 0].mean()
    average_spend = members[:, 1].mean()
```

This code calculates the average customer features in each cluster.

**`set(cluster_labels)`**

Creates a set of unique cluster IDs, removing duplicates.

**`sorted(...)`**

Sorts the cluster IDs so they are processed in ascending order.

**`cluster_labels == cluster_id`**

Creates a Boolean mask. Each position is `True` when that customer's cluster ID matches the current cluster.

**`X[cluster_labels == cluster_id]`**

Uses that mask to select the original customer rows belonging to the cluster.

**`members[:, 0]`**

Selects all rows and the first column: visits per month.

**`members[:, 1]`**

Selects all rows and the second column: monthly spend.

**`.mean()`**

Calculates the average of the selected values.

The program then prints the averages:

```python
print(
    f"Cluster {cluster_id}: visits={average_visits:.2f}, "
    f"monthly spend={average_spend:.2f} thousand"
)
```

These averages are calculated from `X`, not `X_scaled`, so the values are already in the original units.

This makes it easier to describe the clusters in business language.

### Step 10: Calculate the hierarchical linkage matrix

```python
Z = linkage(X_scaled, method="ward")
```

This line uses SciPy's `linkage()` function.

It calculates the hierarchical merge structure from the scaled data using Ward linkage.

The returned matrix `Z` records information about each merge, including:

- The two observations or previously formed clusters being merged.
- The distance or Ward linkage height of the merge.
- The number of original observations contained in the newly formed cluster.

For \(n\) observations, a complete hierarchical merge tree has \(n-1\) merge rows. With eight customers, the complete tree contains seven merges.

**Why is `linkage()` called separately?**

The scikit-learn model is used to obtain the requested flat cluster assignments. SciPy's linkage matrix is used to draw the dendrogram.

Both are run on the same scaled dataset with Ward linkage. The SciPy calculation is a separate computation for visualisation; it is not extracting a linkage matrix from the fitted scikit-learn object.

### Step 11: Create a plotting area

```python
plt.figure(figsize=(10, 5))
```

`plt.figure()` creates a new Matplotlib figure.

`figsize=(10, 5)` sets its width to 10 inches and height to 5 inches.

### Step 12: Draw the dendrogram

```python
dendrogram(
    Z,
    labels=[f"Customer {i}" for i in range(1, len(X) + 1)],
    leaf_rotation=0
)
```

**`Z`**

The hierarchical linkage matrix produced by SciPy.

**`labels=...`**

Creates readable names for the eight observations:

```text
Customer 1
Customer 2
...
Customer 8
```

**`len(X)`**

Returns the number of customer rows. Here it returns 8.

**`range(1, len(X) + 1)`**

Creates the customer numbers from 1 through 8.

**`leaf_rotation=0`**

Keeps the leaf labels horizontal.

The `dendrogram()` function uses the linkage matrix to draw the hierarchy.

### Step 13: Add a title and axis labels

```python
plt.title("Customer Hierarchical Clustering Dendrogram")
plt.xlabel("Customers")
plt.ylabel("Ward linkage distance (scaled feature space)")
```

- `plt.title()` adds the chart title.
- `plt.xlabel()` labels the horizontal axis.
- `plt.ylabel()` labels the vertical axis.

The vertical axis shows the Ward linkage distance in the scaled feature space.

It is not a probability or a percentage.

### Step 14: Adjust the layout

```python
plt.tight_layout()
```

`tight_layout()` adjusts spacing so that chart elements and labels fit more neatly inside the figure.

### Step 15: Save the dendrogram image

```python
plt.savefig("hierarchical_dendrogram.png", dpi=150)
print("\nDendrogram saved as: hierarchical_dendrogram.png")
```

**`plt.savefig(...)`**

Saves the figure to an image file.

**`dpi=150`**

Sets the output resolution to 150 dots per inch.

The image is saved in the current working directory. It is not automatically saved in the same folder as the Python script unless that is the directory from which the program is run.

### Step 16: Understand the limitation of predicting a new customer

The code includes this important explanation:

```python
# AgglomerativeClustering does not implement predict() for new samples.
# For this classroom demonstration, assign a new customer to the nearest
# cluster mean. This is a heuristic, not a native model prediction.
```

Unlike K-Means, scikit-learn's `AgglomerativeClustering` does not expose a standard `predict()` method for new observations.

Why?

Agglomerative clustering builds a hierarchy from the observations supplied during fitting. Adding a new observation would require a defined procedure for incorporating it into that hierarchy.

For this classroom example, the script uses a simpler approach: calculate the mean of each learned cluster and assign the new customer to the nearest cluster mean.

This is a **teaching heuristic**, not a native AgglomerativeClustering prediction.

### Step 17: Read the new customer's values

```python
visits = float(input("\nNew customer - visits per month: "))
spend = float(input("New customer - monthly spend (in thousands): "))
```

- `input()` reads text typed by the user.
- `float()` converts the input to a decimal number.
- The values are stored in `visits` and `spend`.

Use the same feature units and order as the training data.

### Step 18: Create a two-dimensional input array

```python
new_customer = np.array([[visits, spend]])
```

This creates a NumPy array containing one row and two features.

The shape is `(1, 2)`:

- One customer.
- Two features.

### Step 19: Scale the new customer

```python
new_scaled = scaler.transform(new_customer)
```

The scaler uses the means and standard deviations learned from the original training dataset.

Do not fit a new scaler on the single new customer. Doing so would calculate different statistics and make the new customer's values inconsistent with the scaled training data.

Use `transform()` with the already fitted scaler.

### Step 20: Get the cluster IDs

```python
cluster_ids = sorted(set(cluster_labels))
```

This retrieves the unique cluster IDs and sorts them.

For two clusters, there will be two IDs.

### Step 21: Calculate the mean of each cluster in scaled space

```python
scaled_centers = np.array([
    X_scaled[cluster_labels == cluster_id].mean(axis=0)
    for cluster_id in cluster_ids
])
```

This is a list comprehension.

For every cluster ID, it:

1. Selects the scaled customer rows belonging to that cluster.
2. Calculates the mean across rows using `mean(axis=0)`.
3. Adds that mean feature vector to the result.

**What does `axis=0` mean?**

It calculates the mean down each column:

- Mean scaled visits.
- Mean scaled spend.

`np.array(...)` converts the resulting list of cluster means into a NumPy array.

These are the cluster means in scaled feature space.

### Step 22: Calculate distances to the cluster means

```python
distances = np.linalg.norm(scaled_centers - new_scaled[0], axis=1)
```

This line calculates the Euclidean distance from the new customer to every cluster mean.

**`new_scaled[0]`**

Selects the first (and only) scaled customer row.

**`scaled_centers - new_scaled[0]`**

Subtracts the new customer's feature values from each cluster mean.

**`np.linalg.norm(..., axis=1)`**

Calculates the Euclidean length of each difference vector along each row.

For two features, this is:

$$
d(P,\mu)=
\sqrt{(z_1-\mu_1)^2+(z_2-\mu_2)^2}
$$

Where:

- \(z_1,z_2\) are the new customer's scaled features.
- \(\mu_1,\mu_2\) are a cluster's scaled mean features.

The result contains one distance for each cluster.

### Step 23: Find the nearest cluster mean

```python
nearest_position = int(np.argmin(distances))
heuristic_cluster = cluster_ids[nearest_position]
```

**`np.argmin(distances)`**

Returns the index of the smallest distance.

**`int(...)`**

Converts the index to a standard Python integer.

**`cluster_ids[nearest_position]`**

Maps that position back to the actual cluster ID.

The result is stored in `heuristic_cluster`.

Again, this is a nearest-cluster-mean heuristic. It is not a native prediction made by the agglomerative model.

### Step 24: Display the distances and heuristic assignment

```python
print("Distance to each cluster mean (scaled space):",
      [round(float(value), 3) for value in distances])
print("Nearest-cluster-mean assignment:", heuristic_cluster)
print("Note: this is a teaching heuristic; AgglomerativeClustering has no predict() method.")
```

**List comprehension**

Processes each distance.

**`float(value)`**

Converts the numerical value to a standard Python float.

**`round(..., 3)`**

Rounds each distance to three decimal places.

The output displays the distances and the nearest cluster mean.

The smallest distance identifies the selected cluster under this heuristic.

---

## 10. End-to-end flow diagram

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
        AgglomerativeClustering
          n_clusters = 2
          linkage = "ward"
                     |
                     v
            fit_predict(X_scaled)
                     |
                     v
         Start with individual clusters
                     |
                     v
         Find the closest cluster pair
                     |
                     v
             Merge two clusters
                     |
                     v
         Recalculate linkage distances
                     |
                     v
          Repeat until two clusters
                     |
                     v
           Training cluster labels
                     |
             +-------+-------+
             |               |
             v               v
      Print assignments   Calculate cluster
                          averages from X
             |
             v
       SciPy linkage(X_scaled)
             |
             v
          Dendrogram
             |
             v
     Save hierarchical_dendrogram.png

       New customer enters visits + spend
                     |
                     v
         Existing scaler.transform()
                     |
                     v
       Calculate mean of each cluster
                     |
                     v
       Calculate distances to means
                     |
                     v
          Select smallest distance
                     |
                     v
       Nearest-mean teaching heuristic
```

---

## 11. Classroom experiments

Run the program and observe the printed output and dendrogram.

| Visits per month | Spend (thousands) | Experiment |
|---:|---:|---|
| 2 | 1.5 | Similar to one of the lower-value examples |
| 8 | 9 | Similar to one of the higher-value examples |
| 5 | 5 | Try a customer between the apparent groups |
| 10 | 11 | Try values beyond the training examples |
| 3 | 8 | Try mixed feature values |

The new-customer result is a nearest-cluster-mean heuristic. It is not a new observation inserted into the trained hierarchy.

### Experiment 1: Inspect the dendrogram

Open:

```text
hierarchical_dendrogram.png
```

Ask students:

- Which customers merge at relatively low heights?
- Which groups merge later?
- What does a large merge height indicate?
- Where could a horizontal cut be placed to produce two groups?

### Experiment 2: Change the number of clusters

Change:

```python
n_clusters=2
```

to:

```python
n_clusters=3
```

Run the program again.

Ask:

- How many cluster IDs are printed?
- How do the customer assignments change?
- Does a larger number of clusters always produce a more useful segmentation?

No. More clusters create a more detailed partition, but not necessarily a more meaningful one.

### Experiment 3: Compare linkage methods

Try changing:

```python
linkage="ward"
```

to:

```python
linkage="complete"
```

Then try:

```python
linkage="average"
```

Observe how the cluster assignments and dendrogram can change.

For this script, the SciPy call must use the same method if you want the displayed dendrogram to represent the same linkage choice:

```python
Z = linkage(X_scaled, method="complete")
```

For Ward linkage, use Euclidean distance as required by the method.

### Experiment 4: Compare scaled and unscaled data

For learning purposes, compare the results using scaled data and raw data.

The current practical scales features before clustering. If one feature has a much larger numerical range, raw Euclidean distances can be dominated by that feature.

Discuss why feature units matter when an algorithm uses distance.

---

## 12. Important concepts to revise

| Concept | Simple meaning |
|---|---|
| Unsupervised learning | Finding patterns without supplied target labels |
| Clustering | Grouping similar observations |
| Hierarchical clustering | Building a tree of nested groups |
| Agglomerative | Bottom-up clustering: start separately and merge |
| Divisive | Top-down clustering: start together and split |
| Dendrogram | Diagram showing the hierarchy of merges |
| Linkage | Rule for measuring distance between clusters |
| Ward linkage | Chooses merges that minimise the increase in within-cluster variation |
| StandardScaler | Scales features using mean and standard deviation |
| `fit_transform()` | Learns scaling statistics and transforms the training data |
| `fit_predict()` | Fits the clustering model and returns training cluster IDs |
| `cluster_labels` | Cluster ID assigned to each training observation |
| `linkage()` | Builds a hierarchical merge matrix in SciPy |
| `dendrogram()` | Draws the hierarchy from a linkage matrix |
| `inverse_transform()` | Converts scaled values back to original units |
| `np.linalg.norm()` | Calculates vector lengths, used here for Euclidean distances |
| `np.argmin()` | Finds the position of the smallest value |
| `predict()` | Not implemented by this AgglomerativeClustering estimator |

---

## 13. Limitations of Agglomerative Clustering

### 1. The merge decisions are hierarchical

In standard agglomerative clustering, once two clusters are merged, that merge is not undone later in the process. Early decisions can influence the final hierarchy.

### 2. Linkage method changes the result

Single, complete, average, and Ward linkage use different rules. They can produce different cluster structures.

### 3. Feature scaling matters

Distance calculations can be dominated by features with larger numerical ranges. StandardScaler helps address this issue.

### 4. It can be computationally expensive

Hierarchical clustering can require substantial time and memory as the number of observations grows. It is often less suitable than some alternatives for very large datasets.

### 5. Choosing the number of clusters still requires judgement

A dendrogram helps explore possible groupings, but it does not automatically tell us which number of clusters is best for the business problem.

### 6. Cluster IDs are arbitrary

Cluster `0` is not inherently better, more valuable, or more important than cluster `1`.

### 7. New-sample assignment is not built in

Scikit-learn's `AgglomerativeClustering` does not provide a standard `predict()` method. The example's nearest-cluster-mean assignment is a separate heuristic.

### 8. A nearest mean does not prove a good fit

The heuristic always chooses the closest cluster mean, even when the new customer is far from every cluster. Inspect distances and compare the new record with the training-data range.

### 9. Eight customers are not enough for real segmentation

The dataset demonstrates the algorithm and code structure. Real customer segmentation needs substantially more representative data and careful evaluation.

---

## 14. Agglomerative Clustering versus K-Means

Both algorithms perform unsupervised clustering, but they work differently.

| K-Means | Agglomerative Hierarchical Clustering |
|---|---|
| Uses centroids | Builds a hierarchy of merged clusters |
| Repeatedly assigns points and updates centers | Repeatedly merges clusters |
| Requires K before fitting | Can be explored as a hierarchy; this script requests a final K |
| Uses centroid-based distance assignments | Uses a linkage rule to compare clusters |
| Provides `predict()` for new observations | No standard `predict()` method in this estimator |
| Does not normally produce a dendrogram | Naturally represented using a dendrogram |
| Can be efficient for large datasets | Can become expensive for large datasets |

---

## 15. Quick revision: the complete Python workflow

| Python statement | Purpose |
|---|---|
| `np.array(...)` | Stores customer records in a numerical array |
| `StandardScaler()` | Creates a feature scaler |
| `scaler.fit_transform(X)` | Learns scaling statistics and scales training data |
| `AgglomerativeClustering(...)` | Creates the hierarchical clustering model |
| `model.fit_predict(X_scaled)` | Builds clusters and returns training assignments |
| `model.n_clusters` | Displays the requested cluster count |
| `model.linkage` | Displays the selected linkage method |
| `zip(X, cluster_labels)` | Pairs each customer with its cluster ID |
| `set(cluster_labels)` | Gets unique cluster IDs |
| `X[cluster_labels == cluster_id]` | Selects members of one cluster |
| `.mean()` | Calculates feature averages |
| `linkage(X_scaled, method="ward")` | Creates SciPy's hierarchical merge matrix |
| `dendrogram(Z, ...)` | Draws the hierarchy |
| `plt.figure(...)` | Creates a plotting figure |
| `plt.tight_layout()` | Adjusts chart spacing |
| `plt.savefig(...)` | Saves the dendrogram image |
| `scaler.transform(new_customer)` | Scales new data using training statistics |
| `np.linalg.norm(...)` | Calculates Euclidean distances |
| `np.argmin(...)` | Finds the nearest cluster mean |
| `round(value, 3)` | Rounds a displayed distance |

## Final takeaway

The key lesson is that Agglomerative Hierarchical Clustering builds groups from the bottom up, without needing pre-existing class labels.

In this practical:

- **NumPy** stores customer feature values.
- **StandardScaler** scales the features before distance calculations.
- **AgglomerativeClustering** builds the hierarchy and assigns training observations to clusters.
- **Ward linkage** selects merges that minimise the increase in within-cluster variation.
- **SciPy `linkage()`** creates the merge matrix for the dendrogram.
- **SciPy `dendrogram()`** visualises the merge hierarchy.
- **Matplotlib** saves the dendrogram image.
- The new-customer example uses a **nearest-cluster-mean heuristic**, because this estimator does not implement `predict()`.

The main difference from K-Means is that hierarchical clustering builds a tree of cluster relationships. The dendrogram lets us inspect that hierarchy and consider different ways of cutting it into groups.
