# Dimensionality Reduction — Three-Level ML Learning Project

This project introduces **Dimensionality Reduction** using an 8-row student dataset with four numerical features. It follows the same three-level learning path:

1. Human-selected feature reduction.
2. Manual PCA implementation to understand the mathematics.
3. Scikit-learn PCA with visualization and user input.

## 1. Purpose: why reduce dimensions?

A dataset can contain many columns. A large number of features can make data harder to visualize, increase computation, and include redundant information.

Dimensionality reduction represents observations using fewer dimensions while attempting to retain useful structure.

This project reduces four input features to two:

- `study_hours`
- `attendance_percent`
- `assignment_score`
- `previous_marks`

### Why PCA?

Principal Component Analysis (PCA) is a common linear dimensionality-reduction technique. It finds new, perpendicular directions that capture as much variance as possible.

PCA is useful for:
- Visualizing high-dimensional numerical data in 2D or 3D.
- Compressing correlated information.
- Reducing the number of inputs for some downstream workflows.
- Exploring patterns in data.

PCA is not a prediction algorithm and does not use a target label. High variance does not necessarily mean high predictive importance.

## 2. Project structure

```text
dimensionality_reduction_learning_project/
|
+-- 01_condition_based.py
+-- 02_manual_pca.py
+-- 03_sklearn_pca.py
+-- README.md
```

| File | Purpose |
|---|---|
| `01_condition_based.py` | Human chooses original columns to retain |
| `02_manual_pca.py` | Implements the core PCA mathematics |
| `03_sklearn_pca.py` | Scikit-learn PCA, visualization and new input |

## 3. Dataset

| Student | Study hours | Attendance % | Assignment | Previous marks |
|---:|---:|---:|---:|---:|
| 1 | 2 | 60 | 55 | 50 |
| 2 | 3 | 65 | 60 | 55 |
| 3 | 4 | 70 | 65 | 60 |
| 4 | 5 | 75 | 70 | 65 |
| 5 | 6 | 80 | 78 | 75 |
| 6 | 7 | 85 | 82 | 80 |
| 7 | 8 | 90 | 88 | 86 |
| 8 | 9 | 95 | 92 | 90 |

The data is illustrative and deliberately small for classroom inspection. Its features are correlated to make PCA easier to demonstrate. Eight rows are not sufficient for reliable conclusions about real students.

---

# LEVEL 1 — Manual feature selection

Run:

```bash
python 01_condition_based.py
```

The code uses:

```python
selected_indexes = [0, 3]
```

This keeps `study_hours` and `previous_marks`.

A human decides which existing columns to keep. This is **feature selection**, not PCA. The values retain their original meaning; no new mathematical dimensions are learned.

Teaching question: what information might be lost by discarding attendance and assignment score?

---

# LEVEL 2 — Understand PCA manually

Install NumPy and run:

```bash
python -m pip install numpy
python 02_manual_pca.py
```

The manual implementation follows five main steps.

## Step 1: Standardization

PCA is affected by feature scale. For example, attendance values are around 60–95 while study hours are around 2–9.

Standardization converts each feature to mean 0 and standard deviation 1:

\[
z = \frac{x-\mu}{\sigma}
\]

- `x`: original value.
- `mu`: feature mean.
- `sigma`: feature standard deviation.
- `z`: standardized value.

Code:

```python
means = X.mean(axis=0)
stds = X.std(axis=0, ddof=1)
X_scaled = (X - means) / stds
```

`axis=0` calculates a statistic for each column. `ddof=1` uses the sample standard deviation.

## Step 2: Covariance matrix

Covariance indicates how two features vary together.

- Positive covariance: they tend to increase together.
- Negative covariance: one tends to increase as the other decreases.
- Near-zero covariance: little linear co-movement.

```python
cov = np.cov(X_scaled, rowvar=False)
```

`rowvar=False` tells NumPy that columns represent variables and rows represent observations.

## Step 3: Eigenvalues and eigenvectors

PCA uses the eigenvectors and eigenvalues of the covariance matrix.

- **Eigenvector:** a direction in feature space; it defines a principal component direction.
- **Eigenvalue:** the variance associated with that direction.

```python
values, vectors = np.linalg.eigh(cov)
```

`eigh()` is designed for symmetric matrices such as covariance matrices.

## Step 4: Sort by eigenvalue

```python
order = np.argsort(values)[::-1]
values = values[order]
vectors = vectors[:, order]
```

`argsort()` returns sorting indexes. `[::-1]` reverses the order so the largest eigenvalue comes first. Eigenvectors must be reordered in exactly the same way.

## Step 5: Select components and project the data

```python
components = vectors[:, :2]
X_reduced = X_scaled @ components
```

The first two eigenvectors are selected. `@` performs matrix multiplication, projecting each standardized observation onto the two new directions.

The output has two values per row: PC1 and PC2. Each component is a weighted combination of the original features, not one original column.

## Explained variance ratio

```python
ratios = values / values.sum()
```

This gives the proportion of total variance represented by each component. The sum of the first two ratios is the variance retained by the two-dimensional representation.

Retaining 95% of variance does not guarantee 95% prediction accuracy or preserve every type of information.

---

# LEVEL 3 — Scikit-learn PCA

Install dependencies:

```bash
python -m pip install numpy scikit-learn matplotlib
```

Run:

```bash
python 03_sklearn_pca.py
```

## Understand the important code

### Scale the input

```python
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

- `StandardScaler()` creates a scaler.
- `fit()` learns the training data's means and standard deviations.
- `transform()` applies those learned values.
- `fit_transform()` does both.

### Create the PCA model

```python
pca = PCA(n_components=2)
```

`n_components=2` asks PCA to retain two principal components.

### Learn and transform

```python
X_reduced = pca.fit_transform(X_scaled)
```

- `fit()` learns the component directions.
- `transform()` projects rows onto those directions.
- `fit_transform()` does both.

The original shape is `(8, 4)`; the reduced shape is `(8, 2)`.

### Explained variance

```python
pca.explained_variance_ratio_
```

This gives the fraction of total variance captured by each selected component.

```python
pca.explained_variance_ratio_.sum()
```

This gives the total fraction retained by the selected components.

### Component loadings

```python
pca.components_
```

These values show how each standardized original feature contributes to each component. The sign of an entire component can flip without changing the PCA solution's meaning.

### Plot

The script creates `pca_student_visualization.png`. The X-axis is PC1 and the Y-axis is PC2. This helps visualize observations in two dimensions. PCA itself does not assign clusters.

### Transform a new student

```python
new_scaled = scaler.transform(new_row)
new_coordinates = pca.transform(new_scaled)
```

Use the **same fitted scaler and PCA model** that were fitted on the training dataset.

Do not fit a new scaler or PCA on one new row. That would create a different coordinate system. The two output values are PCA coordinates, not a marks prediction or pass/fail classification.

---

## 4. Feature selection vs dimensionality reduction

| Feature selection | PCA dimensionality reduction |
|---|---|
| Keeps selected original columns | Creates new transformed dimensions |
| Example: retain study hours and marks | Example: PC1 and PC2 combine all four features |
| Original feature meaning remains | New components may be harder to interpret |
| Human or algorithm selects columns | PCA learns component directions |

Level 1 demonstrates feature selection. Levels 2 and 3 demonstrate PCA.

## 5. Important limitations

1. **Variance is not predictive importance.** PCA does not inspect a target label.
2. **PCA is linear.** It may not preserve nonlinear structure.
3. **Scaling matters.** Features with larger units can dominate if not scaled appropriately.
4. **Interpretability decreases.** A component combines multiple original features.
5. **Information is discarded.** Fewer dimensions mean some variation is lost.
6. **Outliers matter.** Extreme observations can influence means, covariance and component directions.
7. **Small sample warning.** This 8-row dataset is for teaching, not reliable real-world conclusions.

## 6. Classroom experiments

Change one item at a time:

| Experiment | Observe |
|---|---|
| Set `n_components=1` | Four features become one dimension |
| Set `n_components=3` | Compare variance retained |
| Remove scaling | See the effect of feature units |
| Remove one original feature | Compare learned directions |
| Add an extreme value | Observe outlier influence |
| Change the dataset | PCA learns new directions |

Questions:
1. Why is selecting two columns not the same as PCA?
2. Why do we standardize before PCA?
3. What does an eigenvector represent?
4. What does an eigenvalue represent?
5. Why sort components by eigenvalue?
6. Does 95% variance guarantee 95% prediction accuracy?
7. Why must new data use the same scaler and PCA model?

## 7. Suggested teaching flow

1. Explain the problem of too many features.
2. Show the original 8 rows and 4 columns.
3. Run Level 1 and explain manual feature selection.
4. Run Level 2 and explain standardization, covariance and eigenvectors.
5. Explain projection and explained variance.
6. Run Level 3 and inspect the scatter plot.
7. Enter a new student's data and transform it using the fitted pipeline pieces.
8. Change `n_components` and compare.

**Main takeaway:** PCA does not simply delete columns. It learns new directions from the data and represents each observation using fewer dimensions while retaining as much variance as possible in those selected dimensions.
