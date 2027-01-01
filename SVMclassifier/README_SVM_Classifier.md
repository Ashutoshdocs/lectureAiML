# LEVEL 3 — Support Vector Machine (SVM) with Scikit-learn

## Complete Teaching Guide: From Features to the Maximum-Margin Boundary

This practical explains how a real Support Vector Machine (SVM) classifier learns a boundary to separate students who **PASS** and **FAIL**.

It follows the Python program `03_sklearn_svm.py` and explains feature scaling, support vectors, margins, kernels, the RBF kernel, and the decision function.

---

## 1. Learning Objectives

By the end of this practical, you should be able to:

1. Explain what a Support Vector Machine is.
2. Identify features (`X`) and labels (`y`).
3. Understand a decision boundary.
4. Understand the margin around a boundary.
5. Explain what support vectors are.
6. Understand why feature scaling is important.
7. Explain the role of `StandardScaler()` and `Pipeline`.
8. Understand what a kernel does.
9. Explain the RBF kernel, `C`, and `gamma`.
10. Use `fit()`, `predict()`, and `decision_function()`.
11. Understand why the decision score is not a probability.

---

## 2. What Is a Support Vector Machine?

A Support Vector Machine (SVM) is a supervised machine-learning algorithm used for classification and regression.

In this project, we use SVM for classification.

Our objective is to predict whether a student will:

- `0` = FAIL
- `1` = PASS

We provide the model with three input features:

- Study hours per day.
- Attendance percentage.
- Previous exam marks.

SVM learns a boundary that separates the classes.

The important idea is:

> SVM tries to find a separating boundary with a large margin between the two classes.

### Basic Idea

```text
         FAIL examples          PASS examples

            FAIL                    PASS
              o                       x
          o       o               x       x
              o                       x

                  Decision Boundary
                         |
                         v
                Classify new examples
```

The diagram is conceptual. Our actual dataset has three features, so its boundary exists in a three-dimensional feature space after scaling.

---

## 3. Understand the Dataset

Our program contains 10 student examples.

| Student | Study Hours | Attendance | Previous Marks | Result |
|---|---:|---:|---:|---|
| A | 1 | 45 | 25 | FAIL |
| B | 2 | 55 | 30 | FAIL |
| C | 2 | 65 | 36 | FAIL |
| D | 3 | 70 | 42 | FAIL |
| E | 3 | 80 | 48 | PASS |
| F | 4 | 75 | 50 | PASS |
| G | 5 | 85 | 60 | PASS |
| H | 6 | 90 | 70 | PASS |
| I | 4 | 60 | 35 | FAIL |
| J | 7 | 95 | 82 | PASS |

### Feature Matrix (`X`)

```python
X = np.array([
    [1, 45, 25],
    [2, 55, 30],
    [2, 65, 36],
    [3, 70, 42],
    [3, 80, 48],
    [4, 75, 50],
    [5, 85, 60],
    [6, 90, 70],
    [4, 60, 35],
    [7, 95, 82],
])
```

The columns are:

| Column | Feature |
|---:|---|
| 1 | `study_hours_per_day` |
| 2 | `attendance_percent` |
| 3 | `previous_exam_marks` |

Each row represents one student.

### Target Labels (`y`)

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label belongs to the row at the same position in `X`.

**Remember:** `X` contains student information. `y` contains the correct answers the model learns to predict.

---

## 4. What Is a Decision Boundary?

A decision boundary is the line, curve, or surface that separates different classes.

For a simple two-feature example, imagine:

- X-axis = study hours.
- Y-axis = attendance.

SVM tries to learn a boundary that separates FAIL examples from PASS examples.

In two dimensions, a linear boundary is a line:

$$
w_1x_1 + w_2x_2 + b = 0
$$

For three features, a linear boundary is a plane:

$$
w_1x_1 + w_2x_2 + w_3x_3 + b = 0
$$

In general, the linear decision boundary is:

$$
w^T x + b = 0
$$

Where:

- $x$ = input feature vector.
- $w$ = learned weight vector.
- $b$ = learned bias.
- $w^T x$ = weighted sum of the features.

For a linear SVM:

- One side of the boundary is assigned to one class.
- The other side is assigned to the other class.

Our program uses an RBF kernel, so the learned boundary can be non-linear.

---

## 5. What Is the Margin?

SVM does not simply try to find any boundary that separates the classes.

It tries to find a boundary with a large margin.

The margin is the distance between the decision boundary and the closest training examples from either class.

Conceptually:

```text
       FAIL examples
          o     o

    -------------------  Margin boundary

    ===================  Decision boundary

    -------------------  Margin boundary

          x     x
       PASS examples
```

The closest training examples that help define the margin are called **support vectors**.

For a linear SVM with the standard canonical scaling, the two margin boundaries are:

$$
w^T x + b = +1
$$

and

$$
w^T x + b = -1
$$

The decision boundary is:

$$
w^T x + b = 0
$$

The geometric distance between the two margin boundaries is:

$$
Margin = \frac{2}{\|w\|}
$$

Where $\|w\|$ is the length (Euclidean norm) of the weight vector.

Therefore, maximizing the margin is equivalent to minimizing the weight-vector norm under the standard hard-margin formulation.

---

## 6. What Are Support Vectors?

Support vectors are the training examples that are most important in defining the learned SVM boundary.

They are generally the examples closest to the boundary, or examples that lie inside the margin or are misclassified in a soft-margin model.

Conceptually:

```text
          FAIL examples

             o

        [Support Vector]
                o

    ---------------------- Margin

    ====================== Decision Boundary

    ---------------------- Margin

                x
        [Support Vector]

             x

          PASS examples
```

The highlighted examples are illustrative.

### Why Are They Important?

- They help determine the position of the boundary.
- They help determine the margin.
- Changing or removing important support vectors can change the learned boundary.

In Scikit-learn, the fitted SVC exposes:

```python
model.named_steps["svc"].support_vectors_
```

This contains the support vectors in the transformed feature space used by the SVM.

The number of support vectors per class is available through:

```python
model.named_steps["svc"].n_support_
```

**Important:** With an RBF kernel, the boundary is non-linear. The simple geometric explanation still helps, but the maximum-margin geometry is understood in the kernel's transformed feature space.

---

## 7. What Is a Kernel?

A kernel allows SVM to learn non-linear decision boundaries.

Sometimes the classes cannot be separated well using a straight line or plane in the original feature space.

A kernel helps SVM model more complex relationships without explicitly calculating every transformed feature.

Common kernel options include:

| Kernel | Simple Explanation |
|---|---|
| `linear` | Learns a linear boundary |
| `poly` | Uses polynomial relationships |
| `rbf` | Can learn flexible non-linear boundaries |
| `sigmoid` | Uses a sigmoid-shaped kernel function |

Our program uses:

```python
SVC(kernel="rbf")
```

### What Is the RBF Kernel?

RBF means Radial Basis Function.

It measures similarity between two feature vectors.

Its formula is:

$$
K(x,x') = \exp(-\gamma \|x-x'\|^2)
$$

Where:

- $x$ = first feature vector.
- $x'$ = second feature vector.
- $\|x-x'\|^2$ = squared Euclidean distance.
- $\gamma$ = parameter controlling how quickly similarity decreases with distance.
- $\exp$ = exponential function.

### Understand the Idea

- If two examples are close, their RBF similarity is high.
- If two examples are far apart, their RBF similarity is low.
- The model uses these similarities to learn a flexible boundary.

The RBF kernel is useful when a straight boundary is not sufficient.

---

## 8. Understand the `C` Parameter

Our code uses:

```python
SVC(kernel="rbf", C=1.0, gamma="scale")
```

`C` controls the trade-off between a wider margin and penalties for training examples that violate the margin or are misclassified.

### Smaller C

A smaller value of `C` allows more training errors or margin violations in exchange for a wider, more regularized boundary.

### Larger C

A larger value of `C` penalizes training errors more strongly. The model tries harder to classify the training examples correctly, which can produce a more complex boundary.

| C Value | General Effect |
|---:|---|
| 0.1 | Stronger regularization; more tolerance for training errors |
| 1.0 | Default-style example setting used in this practical |
| 10 | Weaker regularization; stronger penalty for training errors |

These are general tendencies, not guaranteed outcomes for every dataset.

---

## 9. Understand the `gamma` Parameter

For the RBF kernel, `gamma` controls how far the influence of a training example reaches.

Our code uses:

```python
gamma="scale"
```

Scikit-learn calculates a data-dependent value for gamma.

For `gamma="scale"`, the formula is:

$$
\gamma = \frac{1}{n_{features} \times Var(X)}
$$

Where:

- $n_{features}$ = number of input features.
- $Var(X)$ = variance of the training feature matrix used by SVC.

Because our pipeline standardizes the features first, gamma is calculated using the scaled training data.

### General Effect

- Small gamma: each training example has a broader influence; the boundary is generally smoother.
- Large gamma: each training example has a more local influence; the boundary can become more complex.

### C and Gamma Together

| Parameter | Main Effect |
|---|---|
| `C` | Controls the penalty for training errors and margin violations |
| `gamma` | Controls the influence range of examples for the RBF kernel |

Both parameters can strongly affect model complexity.

---

## 10. Why Is Feature Scaling Required?

Our input features have different numerical ranges.

| Feature | Approximate Range |
|---|---|
| Study hours | 1 to 7 |
| Attendance | 45 to 95 |
| Previous marks | 25 to 82 |

SVM relies on distances, dot products, and margin geometry. Features with larger numerical ranges can dominate these calculations.

Feature scaling makes the features more comparable.

### Standardization Formula

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- $x$ = original feature value.
- $\mu$ = mean of the feature.
- $\sigma$ = standard deviation of the feature.
- $z$ = standardized value.

After standardization, each feature has approximately:

- Mean = 0.
- Standard deviation = 1.

### Example

Suppose:

- Attendance = 70.
- Mean attendance = 75.
- Standard deviation = 10.

Then:

$$
z = \frac{70-75}{10}
$$

$$
\boxed{z=-0.5}
$$

### What Does `StandardScaler()` Do?

Scikit-learn provides `StandardScaler()` to perform standardization.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

| Method | Meaning |
|---|---|
| `fit()` | Calculates the mean and standard deviation from training data |
| `transform()` | Applies the learned scaling values |
| `fit_transform()` | Performs both operations |

**Important:** Fit the scaler using training data only. New student data must be transformed using the same training statistics. Do not fit a new scaler separately for each prediction.

---

## 11. Why Do We Use a Pipeline?

Our program uses:

```python
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)
```

A Pipeline combines preprocessing and model training into one workflow.

Our pipeline contains:

1. `StandardScaler()` — standardizes the features.
2. `SVC()` — trains the Support Vector Machine classifier.

### Pipeline During Training

```text
Training Data (X)
       |
       v
StandardScaler()
       |
       v
Scaled Training Data
       |
       v
SVC(kernel="rbf")
       |
       v
Learn Decision Boundary
       |
       v
Trained Pipeline
```

### Pipeline During Prediction

```text
New Student Data
       |
       v
Same Fitted StandardScaler
       |
       v
Scaled New Student Data
       |
       v
Trained SVC
       |
       v
PASS or FAIL
```

### Why Is This Useful?

The pipeline automatically applies the same preprocessing sequence during training and prediction.

It prevents us from accidentally using different scaling rules for the training data and new student data.

It also helps prevent data leakage when used correctly with train/test splits and cross-validation.

---

## 12. Install and Run the Project

### Requirements

- Python 3
- NumPy
- Scikit-learn

Install the libraries:

```bash
python -m pip install numpy scikit-learn
```

Run the program:

```bash
python 03_sklearn_svm.py
```

Example input:

```text
Study hours per day: 5
Attendance percentage: 85
Previous exam marks: 60
```

The program displays:

- Kernel type.
- Number of support vectors per class.
- Total support vectors.
- Predicted class.
- Decision function score.

---

## 13. Understand the Python Program Step by Step

### Step 1 — Import Libraries

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
```

| Library / Function | Purpose |
|---|---|
| `numpy` | Stores student measurements in arrays |
| `make_pipeline` | Combines preprocessing and model steps |
| `StandardScaler` | Standardizes input features |
| `SVC` | Creates the Support Vector Classifier |

`SVC` stands for Support Vector Classification.

### Step 2 — Create the Feature Matrix

```python
X = np.array([
    [1, 45, 25],
    [2, 55, 30],
    [2, 65, 36],
    [3, 70, 42],
    [3, 80, 48],
    [4, 75, 50],
    [5, 85, 60],
    [6, 90, 70],
    [4, 60, 35],
    [7, 95, 82],
])
```

Each row represents one student.

The columns are:

1. Study hours per day.
2. Attendance percentage.
3. Previous exam marks.

`np.array()` stores the data in a numerical array.

### Step 3 — Create the Target Labels

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 0, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label corresponds to the student at the same row position in `X`.

### Step 4 — Build the Pipeline

```python
model = make_pipeline(
    StandardScaler(),
    SVC(kernel="rbf", C=1.0, gamma="scale")
)
```

This creates two connected steps.

**First: `StandardScaler()`**

It calculates scaling statistics from the training data and transforms the features.

**Second: `SVC()`**

It creates the SVM classifier.

Parameters:

| Parameter | Meaning |
|---|---|
| `kernel="rbf"` | Uses the Radial Basis Function kernel |
| `C=1.0` | Controls the penalty for margin violations and training errors |
| `gamma="scale"` | Calculates gamma from the training data's feature variance |

### Step 5 — Train the Model Using `fit()`

```python
model.fit(X, y)
```

This is the training step.

The pipeline:

1. Fits `StandardScaler` on the training features.
2. Transforms the training features.
3. Fits the SVC classifier using the scaled data and labels.
4. Learns the separating boundary and identifies support vectors.

### Step 6 — Inspect the Kernel

```python
model.named_steps["svc"].kernel
```

`named_steps` gives access to the individual components of the fitted pipeline.

`"svc"` is the automatically generated name of the SVC step.

The `kernel` attribute tells us which kernel was selected.

In this project, it is:

```text
rbf
```

### Step 7 — Count Support Vectors

```python
model.named_steps["svc"].n_support_
```

This returns the number of support vectors for each class, in the order of the classes in `classes_`.

For our binary classification task, it returns two counts:

- Support vectors for class 0.
- Support vectors for class 1.

To find the total:

```python
model.named_steps["svc"].support_vectors_.shape[0]
```

Explanation:

- `support_vectors_` contains the fitted support vectors.
- `.shape` returns the dimensions of the array.
- `[0]` selects the number of rows.

These vectors are in the standardized feature space because the SVC is the second step of the pipeline.

### Step 8 — Collect a New Student's Information

```python
hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))
```

- `input()` reads text typed by the user.
- `float()` converts the values into numerical values.

### Step 9 — Create the New Student Array

```python
new_student = np.array([[hours, attendance, marks]])
```

Why two square brackets?

Scikit-learn expects a two-dimensional input structure:

```text
[
    [hours, attendance, marks]
]
```

The outer list represents the collection of students. The inner list represents one student's three features.

### Step 10 — Predict PASS or FAIL

```python
prediction = int(model.predict(new_student)[0])
```

`predict()`:

1. Transforms the new student's data using the fitted scaler.
2. Sends the transformed values to the trained SVC.
3. Uses the learned decision boundary to classify the student.
4. Returns the predicted class.

`[0]` selects the first prediction because we supplied one student.

`int()` converts the returned label to a standard Python integer.

### Step 11 — Convert the Numerical Prediction into Text

```python
names = {0: "FAIL", 1: "PASS"}
print("\nPrediction:", names[prediction])
```

The dictionary converts numerical labels into readable class names.

For example:

```python
names[0]
```

Returns FAIL.

```python
names[1]
```

Returns PASS.

### Step 12 — Understand the Decision Function

```python
decision_score = model.decision_function(new_student)[0]
```

`decision_function()` returns a signed decision score.

For binary SVC:

- Positive score: the example is on the side assigned to `classes_[1]`.
- Negative score: the example is on the side assigned to `classes_[0]`.
- Score near zero: the example is close to the learned decision boundary.

In our dataset, the class order is:

```text
[0, 1]
```

Therefore:

- Positive score indicates the PASS side.
- Negative score indicates the FAIL side.

The magnitude indicates how far the example is from the boundary in the SVM decision-function scale. For an RBF kernel, do not interpret it as an ordinary distance in the original height/attendance/marks units.

**Important:** A decision score is not a probability. A score of 2 does not mean a 200% chance of passing, and a score of 0.8 does not automatically mean an 80% chance.

### Step 13 — Why Does This Program Not Use `predict_proba()`?

By default, `SVC` does not enable probability estimates.

If we set:

```python
SVC(
    kernel="rbf",
    C=1.0,
    gamma="scale",
    probability=True
)
```

Scikit-learn enables probability estimation using an additional calibration procedure.

This adds training work and can produce probability estimates that are not identical to a direct conversion of the decision score.

For this practical, we use `decision_function()` to teach the SVM boundary and margin concept without adding probability calibration.

---

## 14. Understand the Difference Between SVM and Other Algorithms

| Concept | SVM | Logistic Regression | Decision Tree |
|---|---|---|---|
| Main idea | Find a separating boundary with a large margin | Learn weights to estimate class probabilities | Learn feature-based questions |
| Boundary | Linear or non-linear, depending on kernel | Linear in feature space | Piecewise regions formed by splits |
| Main parameters | `C`, `kernel`, `gamma` | Regularization settings | `max_depth`, split criterion |
| Feature scaling | Usually important | Often useful | Usually not required |
| Prediction output | Class and decision score | Class and probability estimates | Class and class proportions |
| Important concept | Support vectors and margin | Weights, bias and sigmoid | Root, branches and leaves |

---

## 15. Classroom Experiments

Run the program using different student details.

| Experiment | Study Hours | Attendance | Previous Marks |
|---|---:|---:|---:|
| A | 2 | 55 | 30 |
| B | 5 | 85 | 60 |
| C | 7 | 95 | 82 |
| D | 4 | 60 | 35 |
| E | 3 | 80 | 48 |

Ask students:

1. What class did the SVM predict?
2. How many support vectors were found?
3. What is the decision function score?
4. Is the score positive or negative?
5. What does a score near zero indicate?
6. Why do we use StandardScaler?
7. What does the RBF kernel do?
8. What happens when `C` changes?
9. What happens when `gamma` changes?
10. Why is a decision score not a probability?

### Experiment 1 — Change the Kernel

Change:

```python
kernel="rbf"
```

To:

```python
kernel="linear"
```

Compare:

- Number of support vectors.
- Predictions.
- Decision scores.

The linear kernel learns a linear boundary. The RBF kernel can learn non-linear boundaries.

### Experiment 2 — Change C

Try:

```python
C=0.1
```

Then:

```python
C=10
```

Observe how the fitted boundary and support vectors may change.

### Experiment 3 — Change Gamma

Try:

```python
gamma="scale"
```

Then:

```python
gamma=0.1
```

And:

```python
gamma=10
```

Observe how the model's decision boundary and predictions may change.

---

## 16. Important Limitations of This Teaching Dataset

This is a tiny, manually created dataset for learning SVM. It is not a reliable real-world student-performance predictor.

- Ten examples are far too few for reliable real-world predictions.
- The labels are supplied by us; the model learns patterns in those labels.
- A complex kernel can overfit a small dataset.
- Model performance must be tested on examples not used for training.
- Real projects need representative data, suitable evaluation, and checks for bias and data quality.

Do not use this demonstration to make real academic decisions about students.

For a real project, use a larger dataset and evaluate the model with an appropriate train/test split or cross-validation.

---

## 17. Important Terms — Quick Revision

| Term | Simple Meaning |
|---|---|
| SVM | A model that learns a separating boundary |
| SVC | Scikit-learn's Support Vector Classification estimator |
| Feature | Input information, such as study hours |
| Label / target | Correct answer, such as PASS or FAIL |
| Decision boundary | Boundary separating the classes |
| Margin | Gap between the boundary and the closest examples |
| Support vector | Training example that helps define the boundary |
| Kernel | Method that allows SVM to model different boundary shapes |
| RBF | Radial Basis Function kernel |
| `C` | Controls the penalty for margin violations and training errors |
| `gamma` | Controls the influence range in an RBF kernel |
| `StandardScaler()` | Standardizes the input features |
| Pipeline | Combines preprocessing and model steps |
| `fit()` | Learns the separating boundary |
| `predict()` | Predicts the class |
| `decision_function()` | Returns a signed decision score |
| `support_vectors_` | Stores the support vectors |
| `n_support_` | Number of support vectors per class |

---

## 18. Complete Flow to Remember

```text
Training Examples (X) + Correct Answers (y)
                    |
                    v
               make_pipeline()
                    |
                    v
               StandardScaler()
                    |
                    v
         Standardize Training Features
                    |
                    v
               SVC(kernel="rbf")
                    |
                    v
                  model.fit()
                    |
                    v
       Learn Boundary and Support Vectors
                    |
                    v
              Trained SVM Model
                    |
                    v
           New Student Information
                    |
                    v
          Apply the Fitted Scaler
                    |
                    v
           Apply the Learned SVM
                    |
             +------+------+
             |             |
             v             v
        predict()    decision_function()
             |             |
             v             v
         PASS/FAIL    Signed Score
```

### One-Line Teaching Summary

A Support Vector Machine learns a decision boundary that separates classes with a large margin, using support vectors to define that boundary. Kernels such as RBF allow it to learn non-linear boundaries.
