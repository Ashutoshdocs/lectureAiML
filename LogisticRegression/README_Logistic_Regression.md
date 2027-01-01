# LEVEL 3 — Real Logistic Regression with Scikit-learn

## Complete Teaching Guide: From Training Examples to Probability and Prediction

This practical explains how a real Logistic Regression model learns weights and bias from labelled student examples and predicts whether a student will **PASS** or **FAIL**.

It connects the mathematical ideas from the earlier Logistic Regression lessons to the Python program `03_logistic_regression.py`.

---

## 1. Learning Objectives

By the end of this practical, you should be able to:

1. Explain what Logistic Regression is.
2. Identify input features (`X`) and target labels (`y`).
3. Understand why Logistic Regression uses a linear equation.
4. Understand weights and bias.
5. Explain the sigmoid function.
6. Understand how a score becomes a probability.
7. Understand the classification threshold.
8. Explain why feature scaling is useful.
9. Understand the role of `StandardScaler()` and `Pipeline`.
10. Explain what `fit()` learns.
11. Use `predict()` and `predict_proba()`.
12. Inspect the learned coefficients and intercept.

---

## 2. What Is Logistic Regression?

Logistic Regression is a supervised machine-learning algorithm commonly used for classification.

In this project, we want to predict whether a student will:

- `0` = FAIL
- `1` = PASS

We provide the model with examples containing:

- Study hours per day.
- Attendance percentage.
- Previous marks.

The model learns patterns from these examples and estimates the probability of PASS or FAIL for a new student.

Although its name contains the word "Regression", Logistic Regression is commonly used for classification.

### Basic Idea

```text
Student Information
        |
        v
  Linear Calculation
        |
        v
      Score (z)
        |
        v
   Sigmoid Function
        |
        v
 Probability (0 to 1)
        |
        v
 Classification Threshold
        |
        v
     PASS or FAIL
```

---

## 3. Understand the Dataset

Our program contains 8 student examples.

| Student | Study Hours | Attendance | Previous Marks | Result |
|---|---:|---:|---:|---|
| A | 1 | 50 | 35 | FAIL |
| B | 2 | 55 | 40 | FAIL |
| C | 2.5 | 60 | 42 | FAIL |
| D | 3 | 65 | 45 | FAIL |
| E | 4 | 75 | 60 | PASS |
| F | 5 | 80 | 65 | PASS |
| G | 6 | 85 | 75 | PASS |
| H | 7 | 95 | 90 | PASS |

### Feature Matrix (`X`)

```python
X = np.array([
    [1, 50, 35],
    [2, 55, 40],
    [2.5, 60, 42],
    [3, 65, 45],
    [4, 75, 60],
    [5, 80, 65],
    [6, 85, 75],
    [7, 95, 90]
], dtype=float)
```

The columns are:

| Column | Feature |
|---:|---|
| 1 | `study_hours` |
| 2 | `attendance` |
| 3 | `previous_marks` |

Each row represents one student.

### Target Labels (`y`)

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label belongs to the student in the corresponding row of `X`.

**Remember:** `X` contains the information given to the model. `y` contains the correct answers that the model learns to predict.

---

## 4. The Linear Equation: Score Calculation

Logistic Regression first calculates a numerical score using a linear equation.

For one feature:

$$
z = wx + b
$$

For multiple features:

$$
z = w_1x_1 + w_2x_2 + w_3x_3 + b
$$

For our student problem:

$$
z =
(w_1 \times StudyHours)
+
(w_2 \times Attendance)
+
(w_3 \times PreviousMarks)
+
b
$$

Where:

- $x_1, x_2, x_3$ = input features.
- $w_1, w_2, w_3$ = learned weights.
- $b$ = learned bias.
- $z$ = linear score.

### What Are Weights?

Weights tell the model how each feature contributes to the score.

For example, a hypothetical equation could be:

$$
z = 0.8x_1 + 0.4x_2 + 0.6x_3 - 2
$$

These numbers are only for explaining the equation. They are not the actual learned parameters of our program.

### What Is Bias?

Bias is an additional value added to the weighted sum.

It allows the model to shift the score instead of forcing the decision boundary to pass through the origin.

The model learns weights and bias during training. We do not manually provide them.

---

## 5. Why Do We Need the Sigmoid Function?

The linear score $z$ can be any real number:

- It can be negative.
- It can be zero.
- It can be positive.
- It can be very large or very small.

But we want a probability between 0 and 1.

The sigmoid function converts the score into a value in that range.

### Sigmoid Formula

$$
\sigma(z) = \frac{1}{1 + e^{-z}}
$$

Where:

- $z$ = linear score.
- $e$ = mathematical constant approximately equal to 2.71828.
- $\sigma(z)$ = sigmoid output.

The output is between 0 and 1.

### Example 1: When z = 0

$$
\sigma(0) = \frac{1}{1 + e^0}
$$

Since $e^0 = 1$:

$$
\sigma(0) = \frac{1}{1 + 1}
$$

$$
\boxed{\sigma(0) = 0.5}
$$

Probability = 50%.

### Example 2: When z = 2

$$
\sigma(2) = \frac{1}{1 + e^{-2}}
$$

$$
\boxed{\sigma(2) \approx 0.881}
$$

Probability is approximately 88.1%.

### Example 3: When z = -2

$$
\sigma(-2) = \frac{1}{1 + e^2}
$$

$$
\boxed{\sigma(-2) \approx 0.119}
$$

Probability is approximately 11.9%.

### Understand the Sigmoid Output

| Linear Score (z) | Approximate Probability |
|---:|---:|
| -5 | 0.67% |
| -2 | 11.92% |
| 0 | 50% |
| 2 | 88.08% |
| 5 | 99.33% |

A larger score produces a larger probability for the positive class, PASS.

---

## 6. How Does Probability Become PASS or FAIL?

The model calculates the probability of the positive class.

We then use a classification threshold to convert that probability into a class.

A common default threshold is 0.5.

The rule is:

$$
Prediction =
\begin{cases}
PASS, & P(PASS) \geq 0.5 \\
FAIL, & P(PASS) < 0.5
\end{cases}
$$

### Example A

Suppose:

$$
P(PASS) = 0.80
$$

Since:

$$
0.80 \geq 0.50
$$

Prediction:

```text
PASS
```

### Example B

Suppose:

$$
P(PASS) = 0.30
$$

Since:

$$
0.30 < 0.50
$$

Prediction:

```text
FAIL
```

**Important:** The default threshold is not a law. In a real project, the threshold can be adjusted based on the costs of false positives and false negatives. Scikit-learn's `predict()` uses the model's default class decision rule; in this binary setup, that corresponds to the 0.5 probability boundary.

---

## 7. How Does the Model Learn Weights and Bias?

We do not manually assign weights and bias.

The training algorithm estimates them from the examples in `X` and the known answers in `y`.

At a high level:

1. Start with model parameters.
2. Calculate scores for training examples.
3. Convert scores into probabilities using the logistic function.
4. Compare predicted probabilities with the correct labels using a loss function.
5. Adjust the parameters to reduce the loss.
6. Repeat the optimization process until a stopping condition is met.

For standard binary Logistic Regression, the commonly used loss is log loss, also called binary cross-entropy.

### Binary Log Loss

For one example:

$$
L = -[y\log(p) + (1-y)\log(1-p)]
$$

Where:

- $y$ = actual label, either 0 or 1.
- $p$ = predicted probability of class 1 (PASS).
- $L$ = loss for that example.

For multiple examples, the average loss is:

$$
J = -\frac{1}{m}
\sum_{i=1}^{m}
\left[
y_i\log(p_i)
+
(1-y_i)\log(1-p_i)
\right]
$$

Where:

- $m$ = number of training examples.
- $y_i$ = actual label for example $i$.
- $p_i$ = predicted probability for example $i$.

The training process searches for model parameters that minimize the objective. Scikit-learn's `LogisticRegression` also applies regularization by default, which helps control overly large coefficients.

**Teaching point:** `fit()` performs this optimization. We do not need to manually calculate each weight.

---

## 8. Why Is Feature Scaling Required?

Our input features have different numerical ranges.

| Feature | Approximate Range |
|---|---|
| Study hours | 1 to 7 |
| Attendance | 50 to 95 |
| Previous marks | 35 to 90 |

A feature with larger numerical values can lead to coefficients on a different scale and can affect the numerical optimization process.

Standardization makes the features more comparable and often helps optimization.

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

The standardized value is -0.5.

### What Does `StandardScaler()` Do?

Scikit-learn provides `StandardScaler()` to perform standardization.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

| Method | Meaning |
|---|---|
| `fit()` | Calculates mean and standard deviation from training data |
| `transform()` | Applies the learned scaling values |
| `fit_transform()` | Performs both operations |

**Important:** Fit the scaler on training data only. New student data must be transformed using the same training statistics. Do not fit a new scaler separately on each prediction.

---

## 9. Why Do We Use a Pipeline?

Our program uses:

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
```

A Pipeline combines multiple machine-learning steps into one workflow.

Our pipeline contains:

1. `StandardScaler()` — prepares the feature scales.
2. `LogisticRegression()` — learns the classification model.

### Pipeline Flow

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
LogisticRegression()
       |
       v
Learn Weights and Bias
       |
       v
Trained Pipeline
```

During prediction:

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
Trained Logistic Regression
       |
       v
Probability and Prediction
```

### Why Is This Useful?

Without a pipeline, we would have to remember to scale the training data and every new student separately.

A pipeline applies the same preprocessing sequence consistently during training and prediction. It also helps prevent data leakage when used correctly with train/test splits and cross-validation.

---

## 10. Install and Run the Project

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
python 03_logistic_regression.py
```

Example input:

```text
Enter study hours per day: 5
Enter attendance percentage: 80
Enter previous marks (0-100): 65
```

The program displays:

- Probability of FAIL.
- Probability of PASS.
- Predicted class.

---

## 11. Understand the Python Program Step by Step

### Step 1 — Import Libraries

```python
import numpy as np
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
```

| Library / Function | Purpose |
|---|---|
| `numpy` | Stores student data in arrays |
| `make_pipeline` | Combines preprocessing and model steps |
| `StandardScaler` | Standardizes input features |
| `LogisticRegression` | Creates the Logistic Regression classifier |

### Step 2 — Create the Feature Matrix

```python
X = np.array([
    [1, 50, 35],
    [2, 55, 40],
    [2.5, 60, 42],
    [3, 65, 45],
    [4, 75, 60],
    [5, 80, 65],
    [6, 85, 75],
    [7, 95, 90]
], dtype=float)
```

- `np.array()` creates a NumPy array.
- Each row represents one student.
- The first value is study hours.
- The second value is attendance.
- The third value is previous marks.
- `dtype=float` stores the values as floating-point numbers.

### Step 3 — Create the Target Labels

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label belongs to the row at the same position in `X`.

### Step 4 — Build the Pipeline

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
```

`make_pipeline()` creates a sequence of steps.

The scaler runs first. Logistic Regression runs second.

The pipeline automatically applies the fitted scaler when we later make predictions.

### Step 5 — Train the Model Using `fit()`

```python
model.fit(X, y)
```

This is the learning step.

The pipeline:

1. Fits `StandardScaler` using the training features.
2. Transforms the training features.
3. Trains Logistic Regression using the transformed features and labels.
4. Stores the fitted scaler and trained classifier.

The Logistic Regression model estimates its coefficients (weights) and intercept (bias) from the examples.

### Step 6 — Collect a New Student's Details

```python
study_hours = float(input("\nEnter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks (0-100): "))
```

- `input()` reads text typed by the user.
- `float()` converts the entered text into a number.

### Step 7 — Create the New Student Array

```python
new_student = np.array([[study_hours, attendance, previous_marks]])
```

Why two square brackets?

Scikit-learn expects a two-dimensional structure:

```text
[
    [study_hours, attendance, previous_marks]
]
```

The outer list represents the collection of students. The inner list represents one student's three features.

### Step 8 — Predict the Class

```python
predicted_class = model.predict(new_student)[0]
```

`predict()`:

1. Scales the new student's input using the fitted scaler.
2. Sends the scaled input to Logistic Regression.
3. Applies the classifier's default decision rule.
4. Returns the predicted class.

`[0]` selects the first prediction because we supplied one student.

### Step 9 — Calculate Class Probabilities

```python
probabilities = model.predict_proba(new_student)[0]
```

`predict_proba()`:

1. Applies the fitted scaler.
2. Calculates the Logistic Regression score.
3. Applies the logistic function.
4. Returns a probability for each class.

For binary classification, the two probabilities add up to 1, apart from possible floating-point rounding.

### Step 10 — Understand `classes_`

```python
class_labels = model.classes_
```

Because we used a Pipeline, `model.classes_` exposes the class labels of the final Logistic Regression estimator.

For this dataset, the class order is:

```text
[0, 1]
```

That means:

- First probability belongs to FAIL.
- Second probability belongs to PASS.

### Step 11 — Match Each Class with Its Probability

```python
probability_by_class = dict(zip(class_labels, probabilities))

probability_fail = probability_by_class[0]
probability_pass = probability_by_class[1]
```

- `zip()` pairs each class label with its probability.
- `dict()` creates a dictionary using the labels as keys.
- `[0]` retrieves the probability for FAIL.
- `[1]` retrieves the probability for PASS.

This avoids assuming that the class order will always be the same in every possible dataset.

### Step 12 — Display the Result

```python
print(f"Probability of FAIL: {probability_fail:.2%}")
print(f"Probability of PASS: {probability_pass:.2%}")
```

The formatting `:.2%` displays a decimal as a percentage with two decimal places.

For example:

```text
0.85 becomes 85.00%
```

The final conditional:

```python
if predicted_class == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")
```

Displays the predicted class.

### Step 13 — Understand What the Model Learned

The fitted Logistic Regression estimator is the final step in the pipeline.

You can inspect its learned parameters:

```python
classifier = model.named_steps["logisticregression"]

print("Learned weights:", classifier.coef_)
print("Learned bias:", classifier.intercept_)
```

- `model.named_steps` accesses individual pipeline components.
- `classifier.coef_` contains the learned weights.
- `classifier.intercept_` contains the learned bias.

**Important:** These coefficients apply to the standardized features because the model was trained after `StandardScaler()`.

The coefficient order matches the original feature order:

1. Study hours.
2. Attendance.
3. Previous marks.

The exact values are learned during training. Do not assume they will be the same if the training data or model settings change.

---

## 12. Understand the Difference Between `predict()` and `predict_proba()`

| Function | What It Returns | Example |
|---|---|---|
| `predict()` | Predicted class | PASS |
| `predict_proba()` | Probability for each class | FAIL: 15%, PASS: 85% |

Suppose the model returns:

```text
Probability of FAIL: 15%
Probability of PASS: 85%
```

The predicted class is PASS because the PASS probability is greater than the default 0.5 threshold.

Remember:

- Probability is a numerical estimate.
- Prediction is the final class decision.

---

## 13. Important Terms — Quick Revision

| Term | Simple Meaning |
|---|---|
| Logistic Regression | A classification algorithm that estimates class probabilities |
| Feature | Input information, such as study hours |
| Label / target | Correct answer, such as PASS or FAIL |
| Weight | Learned coefficient for a feature |
| Bias | Learned intercept added to the weighted sum |
| Linear score (`z`) | Weighted sum of inputs plus bias |
| Sigmoid | Converts a score into a value between 0 and 1 |
| Probability | Estimated chance assigned to a class |
| Threshold | Boundary used to convert probability into a class |
| `StandardScaler()` | Standardizes the input features |
| Pipeline | Combines preprocessing and model steps |
| `fit()` | Learns scaling values and model parameters |
| `predict()` | Returns the predicted class |
| `predict_proba()` | Returns class probability estimates |
| `coef_` | Learned model weights |
| `intercept_` | Learned model bias |

---

## 14. Classroom Experiments

Run the program with different student details.

| Experiment | Study Hours | Attendance | Previous Marks |
|---|---:|---:|---:|
| A | 2 | 55 | 40 |
| B | 5 | 80 | 65 |
| C | 7 | 95 | 90 |
| D | 3 | 65 | 45 |
| E | 4 | 75 | 60 |

Ask students:

1. What probability did the model assign to PASS?
2. What probability did it assign to FAIL?
3. Which class did `predict()` return?
4. Why do the two probabilities add up to approximately 100%?
5. What happens if we change one input feature?
6. Why do we need `StandardScaler()`?
7. Where can we inspect the learned weights and bias?
8. What happens if we remove the scaler from the pipeline?

Let students compare probabilities and predictions for different inputs.

---

## 15. Important Limitations of This Teaching Dataset

This is a tiny, manually created dataset for learning Logistic Regression. It is not a reliable real-world student-performance predictor.

- Eight examples are far too few for reliable real-world predictions.
- The labels are supplied by us; the model learns patterns in those labels.
- The model may not generalize to students outside these examples.
- Real projects need representative data, suitable evaluation, and checks for bias and data quality.
- Do not use this demonstration to make real academic decisions about students.

For a real project, use a larger dataset and evaluate the model on examples that were not used for training.

---

## 16. Complete Flow to Remember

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
            LogisticRegression()
                    |
                    v
                 model.fit()
                    |
                    v
        Learn Weights and Bias from Data
                    |
                    v
             Trained Pipeline
                    |
                    v
          New Student Information
                    |
                    v
          Apply the Fitted Scaler
                    |
                    v
          Calculate Linear Score (z)
                    |
                    v
             Apply Sigmoid
                    |
                    v
          Calculate Probabilities
                    |
                    v
           Apply Classification Rule
                    |
                    v
               PASS or FAIL
```

### One-Line Teaching Summary

Logistic Regression learns weights and bias from labelled examples, calculates a linear score, converts that score into class probabilities using the sigmoid function, and applies a classification rule to predict PASS or FAIL.
