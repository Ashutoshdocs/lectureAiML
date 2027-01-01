# LEVEL 3 — K-Nearest Neighbours (KNN) with Scikit-learn

## Complete Teaching Guide: From Distance Calculation to Prediction

This practical explains how a real K-Nearest Neighbours (KNN) classifier predicts a customer's T-shirt size using height and weight.

It connects the manual KNN example to the Python program `03_sklearn_knn.py`.

---

## 1. Learning Objectives

By the end of this practical, you should be able to:

1. Explain what K-Nearest Neighbours is.
2. Identify features (`X`) and labels (`y`).
3. Understand how KNN calculates distance.
4. Explain why feature scaling is important.
5. Understand the role of `StandardScaler`.
6. Explain why we use a `Pipeline`.
7. Understand the meaning of `n_neighbors=3`.
8. Explain majority voting.
9. Use `predict()` and `predict_proba()`.
10. Inspect the nearest training examples and their distances.

---

## 2. What Is K-Nearest Neighbours?

K-Nearest Neighbours (KNN) is a supervised machine-learning algorithm used for classification and regression.

In this project, we use KNN for classification.

Our problem is:

**Predict a customer's T-shirt size (M or L) using height and weight.**

KNN works by comparing a new customer with examples that are already known.

It follows a simple idea:

> Customers with similar measurements may belong to the same T-shirt size group.

For a new customer, KNN:

1. Calculates the distance between the new customer and known customers.
2. Finds the `K` closest customers.
3. Checks their known T-shirt sizes.
4. Uses majority voting to predict the new customer's size.

### Example

Suppose the three nearest customers have these sizes:

```text
Nearest customer 1: M
Nearest customer 2: L
Nearest customer 3: M
```

The votes are:

- M = 2 votes
- L = 1 vote

Therefore:

```text
Prediction = M
```

This is called **majority voting**.

---

## 3. Understand the Dataset

Our program contains 8 known customers.

Each customer has two input features:

- Height in centimetres.
- Weight in kilograms.

| Customer | Height (cm) | Weight (kg) | T-shirt Size |
|---|---:|---:|---|
| A | 155 | 48 | M |
| B | 160 | 52 | M |
| C | 165 | 58 | M |
| D | 168 | 62 | M |
| E | 175 | 75 | L |
| F | 180 | 82 | L |
| G | 185 | 88 | L |
| H | 190 | 95 | L |

### Feature Matrix (`X`)

```python
X = np.array([
    [155, 48],
    [160, 52],
    [165, 58],
    [168, 62],
    [175, 75],
    [180, 82],
    [185, 88],
    [190, 95]
], dtype=float)
```

The columns are:

| Column | Feature |
|---:|---|
| 1 | Height |
| 2 | Weight |

Each inner list represents one customer.

### Target Labels (`y`)

```python
y = np.array(["M", "M", "M", "M", "L", "L", "L", "L"])
```

- `M` means Medium.
- `L` means Large.

Each label corresponds to the customer in the same row of `X`.

**Remember:** `X` contains the measurements. `y` contains the known T-shirt sizes.

---

## 4. How Does KNN Calculate Distance?

KNN needs a way to measure how close two customers are.

A common distance measure is **Euclidean Distance**.

For two points with two features:

- Point A = $(x_1, y_1)$
- Point B = $(x_2, y_2)$

The Euclidean distance formula is:

$$
d(A,B) = \sqrt{(x_2-x_1)^2 + (y_2-y_1)^2}
$$

For our problem:

- $x$ represents height.
- $y$ represents weight.

Therefore:

$$
d = \sqrt{(Height_2-Height_1)^2 + (Weight_2-Weight_1)^2}
$$

### Manual Distance Example

Suppose a new customer has:

- Height = 170 cm
- Weight = 68 kg

Compare this customer with Customer D:

- Customer D: 168 cm, 62 kg

Apply the formula:

$$
d = \sqrt{(170-168)^2 + (68-62)^2}
$$

$$
d = \sqrt{2^2 + 6^2}
$$

$$
d = \sqrt{4 + 36}
$$

$$
d = \sqrt{40}
$$

$$
\boxed{d \approx 6.325}
$$

The distance is approximately 6.325 in the original measurement space.

A smaller distance means the two customers are closer according to the selected distance measure.

**Important:** This manual calculation uses the original measurements. Our actual Python program standardizes the features first, so its neighbour distances are calculated in scaled feature space.

---

## 5. Why Is Feature Scaling Required?

Look at our two features:

| Feature | Typical Values |
|---|---|
| Height | 155 to 190 cm |
| Weight | 48 to 95 kg |

KNN uses distance to decide which examples are closest.

If one feature has a much larger numerical range than another, it can dominate the distance calculation.

For example, a difference of 10 in height and a difference of 10 in weight are treated as numerically equal by ordinary Euclidean distance, even though the two measurements have different units and distributions.

Feature scaling helps make the features comparable.

### What Is Standardization?

Standardization transforms a feature so that it has approximately:

- Mean = 0
- Standard deviation = 1

The formula is:

$$
z = \frac{x-\mu}{\sigma}
$$

Where:

- $x$ = original feature value.
- $\mu$ = mean of that feature.
- $\sigma$ = standard deviation of that feature.
- $z$ = standardized value.

### Simple Example

Suppose:

- Original height = 170 cm
- Mean height = 172 cm
- Standard deviation = 10 cm

Then:

$$
z = \frac{170-172}{10}
$$

$$
\boxed{z=-0.2}
$$

The standardized value is -0.2.

This means the height is 0.2 standard deviations below the mean.

### What Does `StandardScaler()` Do?

Scikit-learn provides `StandardScaler()` to perform this calculation.

```python
from sklearn.preprocessing import StandardScaler

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
```

Two important methods are used:

| Method | Meaning |
|---|---|
| `fit()` | Calculates the mean and standard deviation from the training data |
| `transform()` | Uses those calculated values to standardize data |
| `fit_transform()` | Performs both operations |

**Important:** The scaler must learn its mean and standard deviation from the training data only. New customer data must be transformed using those same training values. It must not calculate a new mean and standard deviation for each prediction.

---

## 6. What Does K = 3 Mean?

K is the number of nearest neighbours used to make a prediction.

In our program:

```python
KNeighborsClassifier(n_neighbors=3)
```

This means:

- Find the 3 closest known customers.
- Check their T-shirt sizes.
- Count the votes.
- Select the class with the most votes.

### Example: K = 3

Suppose the nearest customers are:

| Neighbour | Known Size |
|---|---|
| 1 | M |
| 2 | L |
| 3 | M |

Vote count:

| Size | Votes |
|---|---:|
| M | 2 |
| L | 1 |

Prediction:

$$
Prediction = M
$$

### What If K = 5?

Suppose the five nearest customers have:

```text
M, L, M, L, M
```

Vote count:

- M = 3
- L = 2

Prediction:

```text
M
```

### Why Does the Value of K Matter?

- Small K: prediction depends heavily on a few nearby examples.
- Large K: prediction considers more examples and may smooth out local patterns.
- Very large K: may include examples that are not very similar to the new customer.

An odd K is often chosen for a two-class problem to reduce the chance of a tie, but ties are still possible in other situations.

---

## 7. What Is Majority Voting?

Majority voting means selecting the class that appears most often among the K nearest neighbours.

For a classification problem:

$$
Predicted\ Class = Mode(Nearest\ Neighbour\ Labels)
$$

Example:

```text
Nearest labels = [M, M, L]
```

Therefore:

```text
Mode = M
```

The predicted class is M.

In this project, scikit-learn performs this voting automatically when we call `predict()`.

---

## 8. Install and Run the Project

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
python 03_sklearn_knn.py
```

Example input:

```text
Enter height in cm: 170
Enter weight in kg: 68
```

The program prints:

- Suggested T-shirt size.
- Vote proportions for each size.
- The nearest training customers.
- Their scaled distances.

---

## 9. Understand the Python Program Step by Step

### Step 1 — Import Libraries

```python
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
```

| Library / Function | Purpose |
|---|---|
| `numpy` | Stores customer measurements in arrays |
| `make_pipeline` | Combines preprocessing and model steps |
| `StandardScaler` | Standardizes height and weight |
| `KNeighborsClassifier` | Creates the KNN classification model |

### Step 2 — Create the Feature Matrix

```python
X = np.array([
    [155, 48],
    [160, 52],
    [165, 58],
    [168, 62],
    [175, 75],
    [180, 82],
    [185, 88],
    [190, 95]
], dtype=float)
```

- `np.array()` creates a NumPy array.
- Each row represents one known customer.
- The first value is height.
- The second value is weight.
- `dtype=float` stores the measurements as floating-point numbers.

### Step 3 — Create the Target Labels

```python
y = np.array(["M", "M", "M", "M", "L", "L", "L", "L"])
```

These are the known T-shirt sizes for the customers.

The first label belongs to the first row in `X`, the second label to the second row, and so on.

### Step 4 — Create the Pipeline

```python
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)
```

This is one of the most important parts of the program.

A Pipeline combines multiple steps into one workflow.

Our pipeline contains two steps:

```text
Input Customer Data
        |
        v
StandardScaler()
        |
        v
KNeighborsClassifier()
        |
        v
Predicted T-shirt Size
```

#### First Step: `StandardScaler()`

It standardizes the height and weight using statistics calculated from the training data.

#### Second Step: `KNeighborsClassifier(n_neighbors=3)`

It finds the three closest training customers and predicts the majority class.

### Why Use a Pipeline?

Without a pipeline, we would have to remember to scale the training data and every new customer separately.

A pipeline automatically applies the same preprocessing sequence during training and prediction.

It helps prevent inconsistent preprocessing.

### Step 5 — Train the Model Using `fit()`

```python
model.fit(X, y)
```

This step prepares the complete workflow.

The pipeline:

1. Fits `StandardScaler` on the training features.
2. Uses the scaler to transform the training features.
3. Fits the KNN classifier using the transformed features and labels.
4. Stores the training examples and their labels for future neighbour searches.

**Important:** KNN is often called a lazy learner. It does not usually build a set of learned decision rules during training. It mainly stores the training examples and performs neighbour calculations when a new prediction is requested.

### Step 6 — Collect a New Customer's Measurements

```python
height = float(input("\nEnter height in cm: "))
weight = float(input("Enter weight in kg: "))
```

- `input()` reads the values typed by the user.
- `float()` converts the entered text into numerical values.

### Step 7 — Create the New Customer Array

```python
new_customer = np.array([[height, weight]])
```

Why two square brackets?

Scikit-learn expects a two-dimensional input structure:

```text
[
    [height, weight]
]
```

The outer list represents the collection of customers. The inner list represents one customer's measurements.

### Step 8 — Predict the T-shirt Size

```python
prediction = model.predict(new_customer)[0]
```

What happens internally?

1. The pipeline standardizes the new customer's measurements using the scaler fitted on the training data.
2. The KNN classifier compares the scaled measurements with the stored scaled training examples.
3. It finds the three nearest customers.
4. It checks their known labels.
5. It performs majority voting.
6. It returns the predicted size.

`[0]` selects the first prediction because we supplied one customer.

### Step 9 — Get Neighbour Vote Proportions

```python
probabilities = model.predict_proba(new_customer)[0]
class_labels = model.classes_
```

`predict_proba()` returns the proportion of neighbour votes for each class.

For example, with three neighbours:

- M receives 2 votes.
- L receives 1 vote.

The vote proportions are:

$$
P(M) = \frac{2}{3} \approx 66.67\%
$$

$$
P(L) = \frac{1}{3} \approx 33.33\%
$$

The program displays the values:

```python
for label, probability in zip(class_labels, probabilities):
    print(f"Size {label}: {probability:.2%}")
```

Explanation:

- `model.classes_` contains the class labels known to the classifier.
- `zip()` pairs each label with its corresponding probability.
- `:.2%` formats the value as a percentage with two decimal places.

**Important:** For this KNN classifier, these values represent the proportion of neighbour votes, not guaranteed real-world probabilities that a customer needs a particular size.

### Step 10 — Access the Pipeline's Individual Steps

```python
scaler = model.named_steps["standardscaler"]
knn = model.named_steps["kneighborsclassifier"]
```

`named_steps` allows us to access individual components of a fitted pipeline by their step names.

- `standardscaler` refers to the fitted scaler.
- `kneighborsclassifier` refers to the fitted KNN classifier.

This is useful when we want to inspect or use an individual pipeline component.

### Step 11 — Standardize the New Customer

```python
scaled_customer = scaler.transform(new_customer)
```

The new customer must be transformed using the same mean and standard deviation learned from the training data.

Do not fit a new scaler on the new customer.

### Step 12 — Find the Nearest Neighbours

```python
distances, indices = knn.kneighbors(scaled_customer)
```

`kneighbors()` returns two important results:

| Result | Meaning |
|---|---|
| `distances` | Distances from the new customer to the nearest training examples |
| `indices` | Positions of those examples in the training dataset |

Because we configured `n_neighbors=3`, it returns three neighbours.

### Step 13 — Display the Nearest Customers

```python
for distance, index in zip(distances[0], indices[0]):
    print(
        f"Height: {X[index, 0]:.0f} cm, "
        f"Weight: {X[index, 1]:.0f} kg, "
        f"Known size: {y[index]}, "
        f"Scaled distance: {distance:.3f}"
    )
```

Explanation:

- `distances[0]` contains the distances for the first new customer.
- `indices[0]` contains the corresponding training row positions.
- `zip()` combines each distance with its matching index.
- `X[index, 0]` retrieves the original height.
- `X[index, 1]` retrieves the original weight.
- `y[index]` retrieves that customer's known T-shirt size.
- `:.3f` displays the distance with three decimal places.

The distances shown are calculated using standardized features. They are not in centimetres or kilograms.

---

## 10. Understand the Difference Between KNN and Decision Tree

| Concept | KNN | Decision Tree |
|---|---|---|
| Main idea | Find nearby examples | Ask questions about features |
| How it predicts | Majority voting | Follow branches to a leaf |
| Training | Stores examples for later neighbour search | Learns decision rules and thresholds |
| Distance calculation | Usually required | Not required |
| Feature scaling | Often important | Usually not required |
| Main parameter | `n_neighbors` | `max_depth` |
| Prediction | Based on nearby training labels | Based on the reached leaf |

### KNN vs Logistic Regression

| Concept | KNN | Logistic Regression |
|---|---|---|
| Learning approach | Instance-based | Learns model coefficients |
| Weights and bias | Does not learn them like Logistic Regression | Learns weights and bias |
| Prediction | Neighbour voting | Probability from a learned function |
| Scaling | Often important | Often important |
| Main parameter | Number of neighbours | Regularization and other model settings |

---

## 11. Classroom Experiments

Run the program with different customer measurements.

| Experiment | Height (cm) | Weight (kg) |
|---|---:|---:|
| A | 170 | 68 |
| B | 160 | 52 |
| C | 180 | 82 |
| D | 175 | 75 |
| E | 190 | 95 |

Ask students:

1. Which three customers are nearest to the new customer?
2. What are their known T-shirt sizes?
3. How many votes does M receive?
4. How many votes does L receive?
5. What is the final prediction?
6. What happens if `n_neighbors=3` changes to `n_neighbors=5`?
7. Why do we standardize the features?
8. What happens if we remove `StandardScaler()`?
9. Why does the pipeline use the same scaler during prediction?

Let students compare the neighbour distances and votes for different inputs.

---

## 12. Important Limitations of This Teaching Dataset

This is a small, manually created dataset for learning KNN. It is not a scientifically validated T-shirt sizing system.

- Eight customers are far too few for reliable real-world recommendations.
- The labels are supplied by us; KNN uses the patterns in those labels.
- Height and weight alone may not determine the correct T-shirt size.
- Real sizing can depend on body measurements, garment design, brand, fit preference, and other factors.
- A real project needs more representative data and evaluation on examples not used for training.

Do not use this demonstration as a real clothing-size recommendation service without appropriate data and validation.

---

## 13. Important Terms — Quick Revision

| Term | Simple Meaning |
|---|---|
| KNN | Predicts using nearby training examples |
| Feature | Input information, such as height or weight |
| Label | Known answer, such as M or L |
| Neighbour | A training example close to the new example |
| K | Number of neighbours considered |
| Euclidean distance | Straight-line distance between points |
| Standardization | Transforming features to a comparable scale |
| `StandardScaler()` | Scikit-learn tool for standardization |
| `Pipeline` | Combines preprocessing and model steps |
| `fit()` | Fits the scaler and stores training examples in KNN |
| `predict()` | Predicts the class using neighbour voting |
| `predict_proba()` | Returns neighbour vote proportions |
| `kneighbors()` | Returns nearest training examples and distances |
| Majority voting | Selecting the class with the most neighbour votes |
| Lazy learner | A model that mainly stores examples and delays much of its work until prediction |

---

## 14. Complete Flow to Remember

```text
Known Customer Data (X) + T-shirt Labels (y)
                    |
                    v
             make_pipeline()
                    |
                    v
             StandardScaler()
                    |
                    v
       Calculate training mean and std
                    |
                    v
        Transform training measurements
                    |
                    v
       KNeighborsClassifier(n_neighbors=3)
                    |
                    v
                model.fit()
                    |
                    v
       Store scaled examples and labels
                    |
                    v
          New customer measurements
                    |
                    v
         Apply the fitted StandardScaler
                    |
                    v
          Calculate neighbour distances
                    |
                    v
           Select 3 nearest customers
                    |
                    v
              Majority voting
                    |
                    v
             Predicted size: M or L
```

### One-Line Teaching Summary

KNN predicts a new example by measuring its distance from known examples, selecting the K nearest neighbours, and choosing the class that receives the most votes.
