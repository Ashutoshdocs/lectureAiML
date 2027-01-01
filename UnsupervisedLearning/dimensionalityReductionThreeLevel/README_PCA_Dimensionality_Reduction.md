# Level 3: Principal Component Analysis (PCA) with Scikit-learn

A beginner-friendly guide to `03_sklearn_pca.py`. This practical reduces four student features to two principal components, visualises the result, and transforms a new student's details using the already-fitted preprocessing and PCA models.

> **Important:** PCA is a dimensionality-reduction technique. PC1 and PC2 are new mathematical coordinates, not marks, grades, probabilities, or pass/fail predictions.

## 1. What will we build?

The dataset contains eight students and four features:

| Student | Study hours | Attendance % | Assignment score | Previous marks |
|---:|---:|---:|---:|---:|
| 1 | 2 | 60 | 55 | 50 |
| 2 | 3 | 65 | 60 | 55 |
| 3 | 4 | 70 | 65 | 60 |
| 4 | 5 | 75 | 70 | 65 |
| 5 | 6 | 80 | 78 | 75 |
| 6 | 7 | 85 | 82 | 80 |
| 7 | 8 | 90 | 88 | 86 |
| 8 | 9 | 95 | 92 | 90 |

PCA transforms the four original columns into two new columns: **Principal Component 1 (PC1)** and **Principal Component 2 (PC2)**.

```text
8 students × 4 original features
              |
              v
       StandardScaler
              |
              v
             PCA
              |
              v
8 students × 2 principal components
              |
              v
     2D scatter plot
```

## 2. Install and run

```bash
python -m pip install numpy scikit-learn matplotlib
python 03_sklearn_pca.py
```

The program saves `pca_student_visualization.png` in the current working directory.

## 3. What is dimensionality reduction?

A feature is an input column in a dataset. A dataset with four columns has four dimensions; one with 100 columns has 100 dimensions.

Dimensionality reduction transforms data into fewer dimensions while trying to preserve useful structure or information.

PCA is one dimensionality-reduction technique. It creates new features from combinations of the original features. It does **not** simply select two of the original columns.

### Why use PCA?

- Make high-dimensional data easier to visualise.
- Reduce the number of input dimensions.
- Represent correlated features more compactly.
- Reduce some redundancy in the data.
- Prepare a compact representation for later analysis or modelling.

PCA is not automatically better than keeping the original features. It can make features harder to interpret and it may discard information.

## 4. What is variance?

Variance measures how spread out values are around their mean.

$$
\sigma^2 = \frac{1}{n}\sum_{i=1}^{n}(x_i-\mu)^2
$$

Where:
- \(x_i\) is an individual observation.
- \(\mu\) is the mean.
- \(n\) is the number of observations.
- \(\sigma^2\) is the variance.

PCA finds directions in the feature space along which the data varies. The first component captures the greatest possible variance. The second captures the greatest possible remaining variance while being perpendicular to the first, and so on.

## 5. What are principal components?

Principal components are new numerical features formed as weighted combinations of the original features.

For example, a component could have a form like:

$$
PC1 = 0.52z_1 + 0.51z_2 + 0.50z_3 + 0.47z_4
$$

These weights are illustrative only. The program learns and prints the actual values.

- \(z_1\): scaled study hours.
- \(z_2\): scaled attendance.
- \(z_3\): scaled assignment score.
- \(z_4\): scaled previous marks.

**PC1** captures the largest possible variance. **PC2** captures the largest remaining variance and is orthogonal to PC1. They are not the original features under new names.

## 6. Why StandardScaler comes before PCA

The features use different units and ranges: study hours may be single digits, while attendance and marks are percentages or scores.

PCA is affected by feature variance. If features are not on comparable scales, a feature with large numerical values can dominate the components.

`StandardScaler` standardises each feature using:

$$
z = \frac{x-\mu}{\sigma}
$$

Where \(x\) is the original value, \(\mu\) is the training-feature mean, and \(\sigma\) is its standard deviation.

For example, if the mean is 5, standard deviation is 2, and the value is 9:

$$
z = \frac{9-5}{2}=2
$$

The result is two standard deviations above the mean.

Scaling is a common choice when features have different units. The right preprocessing depends on what the data represents.

## 7. PCA mathematics in simple terms

PCA performs these conceptual steps:

1. Centre and, in this practical, standardise the feature columns.
2. Analyse how the features vary together using their covariance structure.
3. Find principal directions (eigenvectors) and associated variances (eigenvalues).
4. Order the directions from greatest variance to least.
5. Project each observation onto the selected directions.

The projection can be written as:

$$
X_{\text{reduced}} = ZW
$$

Where:
- \(Z\) is the scaled data.
- \(W\) contains the selected principal-component directions.
- \(X_{\text{reduced}}\) is the lower-dimensional representation.

The code uses Scikit-learn to perform these calculations; you do not need to calculate eigenvectors manually for this practical.

## 8. Explained variance ratio

The fitted PCA model exposes:

```python
pca.explained_variance_ratio_
```

This tells us the proportion of total variance captured by each component.

Suppose the ratios were 0.80 and 0.15 (illustrative values):

- PC1 captures 80%.
- PC2 captures 15%.
- Together they retain 95%.

$$
\text{Retained variance} =
\sum_{j=1}^{k}\text{Explained variance ratio}_j
$$

A retained variance of 95% does **not** mean 95% prediction accuracy. PCA has no target labels and is not evaluating a prediction.

## 9. Component loadings

`pca.components_` contains the weights that define each principal direction.

For four input features and two components, its shape is `(2, 4)`.

A larger absolute loading means that feature contributes more strongly to that component's direction. Positive and negative signs indicate direction relative to the chosen orientation.

The sign of an entire component can be reversed without changing the underlying PCA solution. Therefore, a positive sign is not inherently good and a negative sign is not inherently bad.

## 10. Detailed explanation of the Python program

### Step 1 — Imports

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
```

- `numpy`: stores and manipulates numerical arrays.
- `matplotlib.pyplot`: creates and saves the scatter plot.
- `StandardScaler`: standardises the feature columns.
- `PCA`: learns principal directions and transforms observations.

### Step 2 — Feature names

```python
FEATURES = ["study_hours", "attendance_percent",
            "assignment_score", "previous_marks"]
```

This list names the original columns. The order must match the values in every row of `X`. Uppercase naming is a Python convention often used for constants.

### Step 3 — Training data

```python
X = np.array([
    [2, 60, 55, 50], [3, 65, 60, 55],
    [4, 70, 65, 60], [5, 75, 70, 65],
    [6, 80, 78, 75], [7, 85, 82, 80],
    [8, 90, 88, 86], [9, 95, 92, 90],
], dtype=float)
```

Each row is one student. The columns are study hours, attendance, assignment score, and previous marks—in that order.

- `np.array(...)` converts the list into a NumPy array.
- `dtype=float` stores the values as floating-point numbers.
- `X` contains input features. There is no target `y`, because PCA is unsupervised.

### Step 4 — Print the original data shape

```python
print("LEVEL 3: SCIKIT-LEARN PCA")
print("Features:", FEATURES)
print("Original shape:", X.shape)
```

`X.shape` returns `(8, 4)`: eight rows (students) and four columns (features).

### Step 5 — Create and fit the scaler

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

`StandardScaler()` creates the scaler object.

`fit_transform(X)` combines two operations:

- `fit()` calculates and stores the training mean and standard deviation for each column.
- `transform()` uses those stored values to scale the data.

The result is stored in `X_scaled`. The original `X` remains unchanged.

### Step 6 — Create PCA

```python
pca = PCA(n_components=2)
```

`n_components=2` asks PCA to retain two principal components. The model will learn two directions from the four scaled features.

### Step 7 — Fit PCA and reduce the training data

```python
X_reduced = pca.fit_transform(X_scaled)
```

- `fit()` learns the principal directions from the scaled training data.
- `transform()` projects each training row onto those directions.
- `fit_transform()` performs both operations and returns the transformed data.

The shape changes from `(8, 4)` to `(8, 2)`. The eight students remain; each is now represented by two coordinates.

### Step 8 — Display reduced shape and coordinates

```python
print("\nReduced shape:", X_reduced.shape)
for i, row in enumerate(X_reduced, start=1):
    print(f"Student {i}: PC1={row[0]:.3f}, PC2={row[1]:.3f}")
```

- `X_reduced.shape` displays the new dimensions, expected to be `(8, 2)`.
- `enumerate(..., start=1)` loops through rows and numbers students from 1.
- `row[0]` is PC1; `row[1]` is PC2.
- `:.3f` displays three digits after the decimal point.

These values are PCA coordinates, not marks or percentages.

### Step 9 — Display explained variance

```python
print("\nExplained variance ratio:", pca.explained_variance_ratio_)
print("Total variance retained:",
      f"{pca.explained_variance_ratio_.sum():.2%}")
```

`explained_variance_ratio_` is a fitted-model attribute containing the variance proportion for each selected component.

`.sum()` adds the two ratios. `:.2%` formats the result as a percentage with two decimal places. This is retained input variance, not prediction accuracy.

### Step 10 — Display component loadings

```python
print("\nComponent loadings:")
for component_no, component in enumerate(pca.components_, start=1):
    print(f"PC{component_no}:")
    for feature, loading in zip(FEATURES, component):
        print(f"  {feature}: {loading:.3f}")
```

- `pca.components_` contains the learned principal directions.
- `enumerate(..., start=1)` numbers them PC1, PC2.
- `zip(FEATURES, component)` pairs each original feature name with its weight.
- `loading` is the weight of that feature in the component.
- `:.3f` formats each weight to three decimal places.

### Step 11 — Create the plot and draw the points

```python
plt.figure(figsize=(8, 6))
plt.scatter(X_reduced[:, 0], X_reduced[:, 1], s=90)
```

- `plt.figure(figsize=(8, 6))` creates a figure 8 inches wide and 6 inches high.
- `X_reduced[:, 0]` selects PC1 for all students.
- `X_reduced[:, 1]` selects PC2 for all students.
- `plt.scatter(x, y, s=90)` draws the points; `s` controls marker size.

### Step 12 — Annotate each student

```python
for i, (x, y) in enumerate(X_reduced, start=1):
    plt.annotate(f"Student {i}", (x, y), xytext=(5, 5),
                 textcoords="offset points")
```

- `enumerate` numbers each student.
- `(x, y)` unpacks the PC1 and PC2 coordinates.
- `plt.annotate()` places a text label beside the point.
- `xytext=(5, 5)` offsets the label slightly.
- `textcoords="offset points"` interprets the offset in display points.

### Step 13 — Labels, grid and layout

```python
plt.xlabel("Principal Component 1")
plt.ylabel("Principal Component 2")
plt.title("PCA: Four Features Reduced to Two")
plt.grid(True, alpha=0.3)
plt.tight_layout()
```

- `xlabel()` and `ylabel()` name the axes.
- `title()` adds the chart title.
- `grid(True, alpha=0.3)` displays a lightly transparent grid.
- `tight_layout()` adjusts spacing so labels fit.

The axes are PC1 and PC2, not study hours and attendance.

### Step 14 — Save and display the chart

```python
plt.savefig("pca_student_visualization.png", dpi=150)
print("\nChart saved as pca_student_visualization.png")
plt.show()
```

- `savefig()` saves the figure to a PNG file.
- `dpi=150` sets the image resolution.
- `show()` attempts to display the plot in the active environment. On a headless server, the file may save even if no interactive window appears.

### Step 15 — Read new student input safely

```python
print("\nEnter a new student's details:")
try:
    new_row = np.array([[
        float(input("Study hours per day: ")),
        float(input("Attendance percentage: ")),
        float(input("Assignment score: ")),
        float(input("Previous marks: "))
    ]])
```

- `try` begins a block where invalid input may cause an error.
- `input()` reads text typed by the user.
- `float()` converts each entry to a decimal number.
- The input order must match the training feature order.
- `np.array([[...]])` creates a two-dimensional array with one row and four columns: shape `(1, 4)`.

### Step 16 — Transform the new row using the existing scaler

```python
new_scaled = scaler.transform(new_row)
```

The fitted scaler uses the means and standard deviations learned from the original eight students.

Do **not** fit a new scaler on the single new row. New data must use the same preprocessing learned from the training data so it is expressed in the same scaled coordinate system.

### Step 17 — Transform the new student using the existing PCA model

```python
new_coordinates = pca.transform(new_scaled)
```

The fitted PCA model projects the new student's scaled values onto the same principal directions learned from the training students.

Do **not** call `pca.fit_transform()` on the new student. That would attempt to learn a different PCA basis rather than reusing the training transformation.

### Step 18 — Display the new coordinates and handle invalid input

```python
print("New student's PC1:", round(new_coordinates[0, 0], 3))
print("New student's PC2:", round(new_coordinates[0, 1], 3))
print("These are coordinates, not a marks or pass/fail prediction.")
except ValueError:
    print("Please enter numeric values.")
```

- `[0, 0]` selects the first row, PC1.
- `[0, 1]` selects the first row, PC2.
- `round(value, 3)` rounds the displayed coordinate to three decimal places.
- `except ValueError` catches text that cannot be converted to a number and prints a helpful message.

## 11. End-to-end flow diagram

```text
         Eight student records (X)
                    |
                    v
       Four original feature columns
                    |
                    v
             StandardScaler
                    |
                    v
        scaler.fit_transform(X)
                    |
                    v
               Scaled data
                    |
                    v
             PCA(n_components=2)
                    |
                    v
        pca.fit_transform(X_scaled)
                    |
                    v
           PC1 and PC2 coordinates
                    |
          +---------+----------+
          |                    |
          v                    v
  Explained variance      Component loadings
          |
          v
   Plot PC1 against PC2
          |
          v
 Save pca_student_visualization.png

      New student enters four values
                    |
                    v
   Existing scaler.transform(new_row)
                    |
                    v
   Existing pca.transform(new_scaled)
                    |
                    v
          New PC1 and PC2
```

## 12. Classroom experiments

### Experiment 1 — Understand the shape change

Original shape:

```text
(8, 4)
```

Reduced shape:

```text
(8, 2)
```

Ask:
- Why does the row count remain eight?
- Why does the column count become two?
- Did PCA remove students, or transform their representation?

### Experiment 2 — Retain three components

Change:

```python
pca = PCA(n_components=2)
```

to:

```python
pca = PCA(n_components=3)
```

The reduced shape becomes `(8, 3)`. The existing plot still shows only PC1 and PC2 because it explicitly selects columns 0 and 1.

### Experiment 3 — Compare one, two and three components

Try `n_components=1`, then `2`, then `3`. Compare the total explained variance. Keeping more components cannot reduce the total variance retained, but it also reduces dimensionality less.

### Experiment 4 — Inspect loadings

Look at the absolute loading values for PC1 and PC2. Ask:
- Which original features contribute most strongly to PC1?
- Which contribute to PC2?
- Why are PC1 and PC2 not simply the original feature names?
- Why should a negative loading not be interpreted as a bad result?

### Experiment 5 — Transform a new student

Enter values similar to one of the training students, then values outside the training range. Discuss why the same fitted scaler and PCA transformation must be reused.

## 13. Important concepts to revise

| Concept | Simple meaning |
|---|---|
| Dimensionality reduction | Representing data using fewer dimensions |
| PCA | Finds directions that capture the greatest variance |
| Feature | An original input column |
| Principal component | A new feature formed from weighted combinations of original features |
| PC1 | Direction capturing the greatest variance |
| PC2 | Orthogonal direction capturing the greatest remaining variance |
| Variance | How spread out values are |
| Covariance | How two features vary together |
| Eigenvector | Gives a principal direction |
| Eigenvalue | Indicates variance along a principal direction |
| Loading | Weight of an original feature in a component |
| Explained variance ratio | Proportion of total variance captured by a component |
| StandardScaler | Scales features using mean and standard deviation |
| `fit_transform()` | Learns a transformation and applies it to training data |
| `transform()` | Applies an already-fitted transformation |
| `components_` | Stores learned principal directions |
| `explained_variance_ratio_` | Stores variance proportions for selected components |
| `shape` | Number of rows and columns in an array |

## 14. Limitations and warnings

1. **PCA does not predict a target.** It does not predict marks, pass/fail, or future attendance.
2. **Information can be lost.** Reducing four features to two usually discards some variance.
3. **High variance is not always predictive information.** PCA does not know which features would best predict a target.
4. **Components can be difficult to interpret.** Each component combines multiple original features.
5. **Scaling affects the result.** Different preprocessing can produce different principal components.
6. **PCA is linear.** It may not capture complex nonlinear relationships.
7. **A tiny dataset is only a demonstration.** Eight students are not enough for reliable educational conclusions.
8. **Component signs are arbitrary.** A component and its sign-reversed version represent the same direction.
9. **New data must reuse fitted transformations.** Do not refit the scaler or PCA separately for each new student.

## 15. PCA versus feature selection

| PCA | Feature selection |
|---|---|
| Creates new features | Keeps selected original features |
| Components combine input columns | Selected columns retain original meanings |
| Can represent correlated information compactly | Can remove irrelevant or redundant columns |
| Components may be harder to interpret | Original feature names remain interpretable |
| Ordinary PCA does not use target labels | Some feature-selection methods use target labels |

For example, feature selection might keep `study_hours` and `previous_marks`. PCA might create PC1 and PC2, each combining information from all four original features.

## 16. Quick revision: Python workflow

| Python statement | Purpose |
|---|---|
| `np.array(...)` | Stores student records |
| `FEATURES` | Stores original feature names |
| `X.shape` | Displays rows and columns |
| `StandardScaler()` | Creates a scaler |
| `scaler.fit_transform(X)` | Learns scaling statistics and scales training data |
| `PCA(n_components=2)` | Creates a PCA model retaining two components |
| `pca.fit_transform(X_scaled)` | Learns directions and transforms training data |
| `pca.explained_variance_ratio_` | Shows variance proportions |
| `.sum()` | Adds the selected variance ratios |
| `pca.components_` | Displays principal directions/loadings |
| `zip(FEATURES, component)` | Pairs feature names with loadings |
| `X_reduced[:, 0]` | Selects all PC1 values |
| `X_reduced[:, 1]` | Selects all PC2 values |
| `plt.scatter(...)` | Draws the reduced data |
| `plt.annotate(...)` | Labels plotted students |
| `plt.savefig(...)` | Saves the chart |
| `scaler.transform(new_row)` | Scales new data with training statistics |
| `pca.transform(new_scaled)` | Projects new data onto learned components |
| `try` / `except ValueError` | Handles invalid numeric input |

## Final takeaway

PCA reduces dimensions by creating new features that preserve as much variance as possible.

In this practical:

- **NumPy** stores the student data.
- **StandardScaler** standardises the original features.
- **PCA** learns principal directions.
- **`n_components=2`** requests two new dimensions.
- **`fit_transform()`** learns the PCA directions and transforms training records.
- **`explained_variance_ratio_`** shows how much variance each component retains.
- **`components_`** shows the weights for each principal direction.
- **Matplotlib** plots the two-dimensional representation.
- The already-fitted scaler and PCA model transform a new student's details into the same coordinate system.

Remember: PC1 and PC2 are not marks or predictions. They are new coordinates that summarise variation in the original four features.
