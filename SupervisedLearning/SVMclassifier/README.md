# Support Vector Machine (SVM) — Three-Level Learning Project

A beginner-friendly teaching project that introduces **why SVM is used, how its decision boundary works, and how Scikit-learn trains an SVM model**.

We use one small problem throughout: predict whether a student is likely to **PASS or FAIL** using:
- Study hours per day
- Attendance percentage
- Previous exam marks

The training dataset has only **10 examples** so that students can inspect the rows. It is a teaching dataset, not a reliable model for real academic decisions.

---

## 1. What problem are we solving?

A teacher wants to estimate whether a student may pass an exam. The program receives a student's study hours, attendance, and previous marks, then predicts PASS or FAIL.

This is a **classification problem** because the output is a category.

### Why do we need Machine Learning?

We could write `if/else` rules ourselves. But then we must manually decide the rules and thresholds. Machine Learning lets us provide examples with known answers and asks an algorithm to learn a useful pattern.

SVM is one algorithm that learns a boundary to separate classes.

---

## 2. What is Support Vector Machine?

**Support Vector Machine (SVM)** is a supervised Machine Learning algorithm. It is commonly used for classification and can also be adapted for regression.

Imagine plotting examples on a graph:
- FAIL students are one group.
- PASS students are another group.

SVM tries to find a boundary that separates the groups. For a linear SVM, that boundary is a line in two dimensions or a plane (more generally, a hyperplane) in higher dimensions.

The important SVM idea is not just finding any boundary. It tries to find a boundary with the **maximum margin**.

### What is a margin?

The margin is the gap between the decision boundary and the closest training examples from either class.

SVM tries to make this gap as wide as possible while classifying the training examples appropriately (with the amount of allowed error controlled by the settings).

### What are support vectors?

The training examples closest to the decision boundary are called **support vectors**. These examples are especially important because they help determine where the boundary is positioned.

A useful classroom analogy:
- The decision boundary is a fence separating two groups.
- The margin is the safety gap around the fence.
- Support vectors are the closest examples that help position the fence.

---

## 3. Why choose SVM?

SVM is useful when:
- We need a clear separating boundary between categories.
- The number of features is moderate or large.
- A margin-based classifier is appropriate.
- The classes may be separated by a non-linear boundary using a kernel.

SVM is not always the best choice. It can require careful feature scaling and parameter tuning, and it may be less convenient on very large datasets.

---

## 4. Project structure

```text
svm_classifier_learning_project/
|
|-- 01_condition_based.py
|-- 02_manual_svm.py
|-- 03_sklearn_svm.py
|-- README.md
```

The same student problem is used at three levels.

---

# LEVEL 1 — Human-written conditions

File: `01_condition_based.py`

Run:

```bash
python 01_condition_based.py
```

The program asks the user for three values. `input()` reads text typed by the user. `float()` converts that text into a number.

Example:

```python
if hours >= 3 and attendance >= 75 and marks >= 40:
    result = "PASS"
```

In plain English: if the student studies at least three hours, has at least 75% attendance, and previous marks of at least 40, predict PASS.

**Does it learn?** No. A human wrote the conditions. The computer only follows them.

Teaching purpose: understand the problem before introducing the SVM algorithm.

---

# LEVEL 2 — Understand a linear decision boundary manually

File: `02_manual_svm.py`

Run:

```bash
python 02_manual_svm.py
```

This program uses two features (study hours and attendance) to demonstrate the basic mathematics of a linear classifier.

The score is:

\[
score = w_1x_1 + w_2x_2 + b
\]

Where:
- \(x_1\) = study hours
- \(x_2\) = attendance
- \(w_1\), \(w_2\) = weights
- \(b\) = bias

The program manually sets:

```python
weight_hours = 1.0
weight_attendance = 0.04
bias = -4.0
```

Then calculates:

```python
score = (weight_hours * hours) + (weight_attendance * attendance) + bias
```

If the score is zero, the input is exactly on the decision boundary. A positive score is classified as PASS and a negative score as FAIL.

### What is the decision boundary?

The boundary is where:

\[
w_1x_1 + w_2x_2 + b = 0
\]

This is a line in this two-feature example.

### Important limitation of Level 2

This is a **manual linear-classifier demonstration**, not a trained SVM. We selected the weights and bias ourselves. We did not solve SVM's maximum-margin optimization problem, identify support vectors, or learn parameters from the dataset.

It teaches the idea of a score and a boundary before we use the actual SVM.

---

# LEVEL 3 — Actual SVM using Scikit-learn

File: `03_sklearn_svm.py`

Install:

```bash
python -m pip install numpy scikit-learn
```

Run:

```bash
python 03_sklearn_svm.py
```

## 5. Read the code step by step

### Step 1 — Import libraries

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
```

- `numpy` stores numerical training examples in arrays.
- `make_pipeline` connects preprocessing and model training into one workflow.
- `StandardScaler` standardizes feature values.
- `SVC` means Support Vector Classification, Scikit-learn's SVM classifier.

### Step 2 — Prepare features

```python
X = np.array([
    [1, 45, 25],
    ...
])
```

Each row is one student and follows this order:

```text
[study_hours, attendance, previous_marks]
```

For example, `[4, 75, 50]` means four study hours, 75% attendance, and 50 previous marks.

`X` is called the feature matrix. It has rows (students) and columns (features).

### Step 3 — Prepare labels

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
```

- `0` = FAIL
- `1` = PASS

Each label belongs to the feature row at the same index. The algorithm uses these known answers during training.

### Step 4 — Create the pipeline

```python
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)
```

A **pipeline** connects multiple steps so that they run in the correct order.

First:

```python
StandardScaler()
```

StandardScaler transforms each feature to a comparable scale, using the mean and standard deviation learned from the training data.

Why is scaling important?

Our features have different ranges:
- Study hours may be between 1 and 7.
- Attendance may be between 45 and 95.
- Previous marks may be between 25 and 82.

SVM uses distances and dot products in its calculations. A feature with a much larger numerical range can dominate if we do not scale the features.

Next:

```python
SVC(kernel="rbf", C=1.0, gamma="scale")
```

This creates the SVM classifier.

| Parameter | Meaning |
|---|---|
| `kernel="rbf"` | Allows a non-linear decision boundary. |
| `C=1.0` | Controls the trade-off between a wider margin and classification errors on training examples. |
| `gamma="scale"` | Sets the RBF kernel's gamma based on the training data and feature count. |

### What is a kernel?

A kernel lets SVM learn more complex boundaries without explicitly creating all the transformed feature dimensions itself.

Common kernel choices:
- `linear`: a straight decision boundary (hyperplane).
- `rbf`: can form curved, non-linear boundaries.
- `poly`: polynomial-shaped relationships.
- `sigmoid`: another kernel option, less commonly the default choice for general SVM use.

For this demo we use RBF because it introduces the idea that the boundary does not always need to be a straight line.

### What is `C`?

`C` controls how strongly the model tries to classify training examples correctly:
- A larger `C` penalizes training errors more strongly and may create a more complex boundary.
- A smaller `C` allows more training errors in exchange for a stronger preference for a wider, smoother margin.

The best value depends on the data. It should be selected using validation or cross-validation, not by assuming one value is always best.

### What is `gamma` in RBF?

`gamma` controls how far the influence of an individual training example reaches:
- Larger gamma: influence is more local; the boundary can become more detailed.
- Smaller gamma: influence is broader; the boundary is smoother.

A very large gamma can overfit. A very small gamma can underfit.

### Step 5 — Train the model

```python
model.fit(X, y)
```

`fit()` starts the training process.

Because this is a pipeline, Scikit-learn:
1. Learns scaling statistics from `X`.
2. Transforms the training features.
3. Trains the SVM using the transformed values and labels in `y`.
4. Finds a decision boundary based on the selected kernel and SVM settings.

The actual optimization is handled by Scikit-learn; we do not calculate the support vectors by hand.

### Step 6 — Inspect support vectors

```python
model.named_steps["svc"].n_support_
```

`named_steps` gives access to a particular step in a pipeline by its name. Here, `"svc"` is the SVM step.

`n_support_` reports how many support vectors belong to each class.

```python
model.named_steps["svc"].support_vectors_
```

This contains the support-vector coordinates in the **scaled feature space**, not the original units.

Support vectors are the training examples that help define the learned boundary.

### Step 7 — Get new user input

```python
hours = float(input(...))
attendance = float(input(...))
marks = float(input(...))
```

`input()` reads what the user types. `float()` converts it to a number.

### Step 8 — Create a 2D array

```python
new_student = np.array([[hours, attendance, marks]])
```

Scikit-learn expects a two-dimensional matrix:
- One row = one student.
- Three columns = three features.

Even for one student, we use two pairs of square brackets.

The pipeline applies the same scaler learned during training before sending the values to the SVM.

### Step 9 — Predict the class

```python
prediction = int(model.predict(new_student)[0])
```

`predict()` returns the predicted class. `[0]` extracts the result for the first row.

### Step 10 — Understand the decision score

```python
decision_score = model.decision_function(new_student)[0]
```

`decision_function()` returns a signed decision score:
- Positive and negative signs indicate opposite sides of the learned boundary.
- A value near zero indicates a point close to the boundary.
- A larger absolute value generally indicates a point farther from the boundary in the model's decision-score scale.

For an RBF kernel, this is **not the raw geometric distance in the original feature units**. It is also not a calibrated probability.

### Why does this code not use `predict_proba()`?

`SVC` does not provide probability estimates by default. Setting `probability=True` enables probability calibration, which adds extra computation and training work.

For this beginner project, we use `decision_function()` to inspect the model's position relative to the boundary without introducing probability calibration.

---

## 6. What does SVM learn?

At a high level, SVM learns a decision boundary that separates the labelled examples while aiming for a large margin.

For a linear SVM, the decision function has the form:

\[
f(x) = w \cdot x + b
\]

The boundary is:

\[
w \cdot x + b = 0
\]

The sign of the score determines the side of the boundary. In the actual project, we use an RBF kernel, so the boundary can be non-linear.

The support vectors are the training examples that are most important in defining the boundary.

---

## 7. How does SVM handle noise?

Noise means incorrect, unusual, or misleading information:
- A student who studies a lot may still fail due to illness.
- Attendance could contain an incorrect value.
- Previous marks may not reflect current preparation.

SVM's `C` parameter controls the trade-off between fitting training examples and maintaining a wider margin. A smaller `C` allows more training errors and can reduce overfitting in some situations. But SVM does not automatically clean noisy data.

Wrong labels, biased examples, and poorly chosen settings can still produce poor predictions.

---

## 8. Complete program flow

```text
Start
  |
  v
Import NumPy and Scikit-learn tools
  |
  v
Prepare X (features) and y (labels)
  |
  v
Create Pipeline
  |
  +--> StandardScaler
  |
  +--> SVC with RBF kernel
  |
  v
Call model.fit(X, y)
  |
  +--> Learn scaling values
  |
  +--> Scale training features
  |
  +--> Train SVM and identify support vectors
  |
  v
Trained SVM model
  |
  v
Ask user for a new student's values
  |
  v
Pipeline scales the new values
  |
  v
SVM evaluates the decision function
  |
  v
Predict PASS or FAIL
  |
  v
Display prediction and decision score
  |
  v
End
```

---

## 9. Compare the three levels

| Level | What happens? | Does it learn? |
|---|---|---|
| 1 — Conditions | Human writes `if/else` rules | No |
| 2 — Manual linear classifier | Human chooses weights and bias and calculates a score | No |
| 3 — Scikit-learn SVM | Algorithm learns a boundary from labelled examples | Yes |

The key transition is Level 2 to Level 3: we stop choosing the weights ourselves and let the SVM training process determine a boundary from data.

---

## 10. Classroom experiments

Change one setting at a time and observe the result:

1. Change `kernel="rbf"` to `kernel="linear"`. What changes?
2. Try `C=0.1`, `C=1.0`, and `C=10.0`. Compare predictions and support-vector counts.
3. Try `gamma="scale"` and `gamma="auto"`.
4. Remove `StandardScaler()` temporarily and discuss why feature scale matters.
5. Change one training label in `y` and retrain.
6. Try different student inputs and inspect the decision score.

With only ten training rows, results can change significantly. These are demonstrations, not rigorous model evaluations.

---

## 11. Important terms

| Term | Simple meaning |
|---|---|
| SVM | Algorithm that learns a separating boundary |
| Hyperplane | A line, plane, or higher-dimensional separating boundary |
| Margin | Gap between the boundary and closest examples |
| Support vectors | Closest training examples that help define the boundary |
| Kernel | Method that allows SVM to learn non-linear boundaries |
| Linear kernel | Straight separating boundary |
| RBF kernel | Kernel that can learn curved boundaries |
| `C` | Trade-off between margin size and training errors |
| `gamma` | Controls influence range for RBF kernel |
| `StandardScaler` | Brings numerical features to comparable scales |
| `fit()` | Train the model |
| `predict()` | Predict a class |
| `decision_function()` | Return a signed decision score |
| `n_support_` | Number of support vectors in each class |

---

## 12. Limitations and responsible use

- Ten examples are for learning, not reliable real-world prediction.
- SVM usually needs feature scaling.
- Kernel and parameter choices can strongly affect results.
- Training can become expensive on very large datasets.
- Decision scores are not calibrated probabilities.
- A model can learn bias from its training data.

Do not use this toy project to make real academic decisions about students. A real project needs more representative data, separate test data, suitable evaluation metrics, and fairness checks.

---

## 13. Final teaching summary

1. Level 1: We write conditions and the computer follows them.
2. Level 2: We manually calculate a linear score and classify based on its sign.
3. Level 3: We provide labelled examples; SVM learns a decision boundary.
4. SVM aims to find a boundary with a large margin.
5. The closest training examples that help define the boundary are support vectors.
6. Kernels such as RBF allow non-linear boundaries.
7. Scaling matters because SVM is sensitive to feature magnitudes.
