# K-Nearest Neighbours (KNN) — Full Beginner-Friendly Teaching Project

## Project purpose

Teach K-Nearest Neighbours from zero using one simple question:

> Will a Medium or a Large T-shirt fit this customer?

The model uses two measurements:

- Height in centimetres
- Weight in kilograms

It predicts one of two labels:

- `M` = Medium
- `L` = Large

The project has three programs. Each program solves the same problem, but introduces one new level of thinking.

| File | Approach | What the learner discovers |
|---|---|---|
| `01_condition_based.py` | Manually written rules | A normal program follows rules written by a person |
| `02_manual_knn.py` | Distance + neighbour voting | KNN predicts by looking at similar examples |
| `03_sklearn_knn.py` | Scikit-learn KNN | A library performs the same KNN workflow for us |

The dataset has only eight examples so the learner can inspect every row.

**Important:** This is an educational example, not a real clothing-size recommendation system. Actual fit depends on body measurements, garment design, brand sizing and personal preference.

---

# Part 1 — Understand the problem

## 1. What problem are we solving?

Imagine a clothing shop. A customer tells us their height and weight. The shop wants to suggest a T-shirt size.

We have information about customers who already selected a size. Can we use those examples to suggest a size for a new customer?

This is a Machine Learning problem because we want the computer to use examples to make a prediction.

## 2. What is classification?

Classification means predicting a category or label.

Examples:

- Email: spam or not spam
- Transaction: suspicious or normal
- T-shirt: Medium or Large

Our output is `M` or `L`, so this is a classification problem.

It is binary classification because there are two classes.

## 3. What is KNN?

KNN means **K-Nearest Neighbours**.

Break the name into three parts:

- **K**: How many nearby examples should we look at?
- **Nearest**: Which examples are closest to the new example?
- **Neighbours**: The existing examples in our dataset.

Imagine moving into a new neighbourhood and asking three nearby people which local shop is best. If two recommend Shop A and one recommends Shop B, you may choose Shop A.

KNN uses a similar voting idea:

1. Keep examples whose answers are already known.
2. Receive a new example.
3. Calculate how close the new example is to the known examples.
4. Find the K closest examples.
5. Let those neighbours vote.
6. Predict the class with the most votes.

KNN is called a **supervised learning** algorithm because the training examples include known labels.

---

# Part 2 — Understand the dataset

We use this small dataset in all three programs.

| Customer | Height (cm) | Weight (kg) | Size |
|---|---:|---:|---|
| A | 155 | 48 | M |
| B | 160 | 52 | M |
| C | 165 | 58 | M |
| D | 168 | 62 | M |
| E | 175 | 75 | L |
| F | 180 | 82 | L |
| G | 185 | 88 | L |
| H | 190 | 95 | L |

### Features and labels

- **Features (`X`)**: Height and weight. These are the inputs.
- **Label (`y`)**: T-shirt size. This is the answer the model must predict.

For example:

```text
X = [height, weight]
y = size
```

A known customer might be:

```text
X = [168, 62]
y = M
```

The model uses these known examples to classify a new customer.

---

# Part 3 — Program 1: Condition-based prediction

File: `01_condition_based.py`

## 4. What does this first program do?

It asks for height and weight and applies rules written by us.

```python
height = float(input("Enter height in cm: "))
weight = float(input("Enter weight in kg: "))

if height < 175 and weight < 75:
    prediction = "M"
else:
    prediction = "L"

print("Suggested T-shirt size:", prediction)
```

### Read it in plain English

1. Ask the customer for height.
2. Convert the typed value into a number.
3. Ask for weight.
4. Check whether height is below 175 AND weight is below 75.
5. If both conditions are true, display M.
6. Otherwise, display L.

### What should the learner notice?

Who decided the thresholds 175 and 75?

**We did.** The program does not inspect previous customer examples or learn a pattern.

This is ordinary condition-based programming, not KNN.

The thresholds are invented for teaching and are not real sizing standards.

---

# Part 4 — Program 2: Calculate distances manually

File: `02_manual_knn.py`

Now we improve the first program.

Instead of deciding with fixed conditions, we compare the new customer with the eight known customers.

## 5. What is distance?

Imagine two customers:

- Customer A: height 160 cm, weight 52 kg
- New customer: height 162 cm, weight 54 kg

Their height difference is 2 and weight difference is 2.

They are close to each other in our two-feature space.

KNN uses distance to measure how close examples are.

## 6. Euclidean distance formula

For two features (height and weight):

```text
distance = square root(
    (new height - known height)^2
    +
    (new weight - known weight)^2
)
```

In mathematical notation:

`d = sqrt((x2 - x1)^2 + (y2 - y1)^2)`

Do not worry about memorizing the formula. Think of it as measuring the straight-line distance between two points.

### Small calculation

New customer:

```text
Height = 162
Weight = 54
```

Known customer:

```text
Height = 160
Weight = 52
```

Calculation:

```text
Height difference = 162 - 160 = 2
Weight difference = 54 - 52 = 2

Distance = sqrt(2^2 + 2^2)
         = sqrt(4 + 4)
         = sqrt(8)
         = 2.83 approximately
```

A smaller distance means the two customers are closer according to these features.

## 7. What is K?

K is the number of neighbours that get to vote.

If `k = 3`, the algorithm checks the three nearest known customers.

Example:

| Neighbour | Distance | Known size |
|---|---:|---|
| A | 2.83 | M |
| B | 5.66 | M |
| C | 8.49 | L |

Votes:

- M gets 2 votes.
- L gets 1 vote.

Prediction = M.

This is called **majority voting**.

### What if K changes?

- K = 1: Only the nearest example votes.
- K = 3: Three nearest examples vote.
- K = 5: Five nearest examples vote.

A very small K can be sensitive to one unusual example. A larger K considers more examples, but may smooth away local patterns.

For a fair comparison, K is usually selected using validation data rather than choosing it based on the final test set.

## 8. Read the important functions in Program 2

### `import math`

```python
import math
```

Loads Python's built-in mathematics tools. We use it for square root.

### `math.sqrt()`

```python
distance = math.sqrt(8)
```

Calculates the square root.

### `for customer in customers`

```python
for customer in customers:
    ...
```

Visits each known customer one at a time.

Think: "Take customer A, calculate distance. Then take customer B, calculate distance. Continue until all customers have been checked."

### `distances.append()`

```python
distances.append((distance, known_size))
```

Adds a distance and its customer's known size to a list.

For example:

```text
(2.83, M)
(5.66, M)
(8.49, L)
```

### `distances.sort()`

```python
distances.sort(key=lambda item: item[0])
```

Sorts the list from the smallest distance to the largest.

- `key=` tells Python what value to use for sorting.
- `lambda item: item[0]` means use the first part of each pair, which is the distance.

### `distances[:k]`

```python
nearest_neighbours = distances[:k]
```

Takes the first K items after sorting.

If K is 3, it takes the three nearest customers.

### Majority voting

```python
if size == "M":
    medium_votes += 1
else:
    large_votes += 1
```

Counts how many of the nearest neighbours belong to each class.

The class with the larger number of votes wins.

## 9. Important limitation in Program 2

Height is measured in hundreds of centimetres, while weight is measured in tens of kilograms.

A numerical feature with a larger scale can dominate the distance calculation.

This is why Program 3 introduces `StandardScaler`.

Program 2 intentionally uses raw Euclidean distance so the learner can see the basic distance calculation. It is not the best final approach when feature scales differ.

---

# Part 5 — Program 3: Actual KNN using Scikit-learn

File: `03_sklearn_knn.py`

Now we use Scikit-learn to perform the KNN workflow.

## 10. Install libraries

```bash
python -m pip install numpy scikit-learn
```

- NumPy: stores numerical data in arrays.
- Scikit-learn: provides machine learning algorithms and preprocessing tools.

Run:

```bash
python 03_sklearn_knn.py
```

## 11. Full code

```python
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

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

y = np.array(["M", "M", "M", "M", "L", "L", "L", "L"])

model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)

model.fit(X, y)

height = float(input("Enter height in cm: "))
weight = float(input("Enter weight in kg: "))

new_customer = np.array([[height, weight]])

prediction = model.predict(new_customer)[0]

probabilities = model.predict_proba(new_customer)[0]
class_labels = model.classes_

print("Suggested T-shirt size:", prediction)

for label, probability in zip(class_labels, probabilities):
    print(f"Size {label}: {probability:.2%}")
```

The actual project file also prints the nearest training customers and their distances.

---

# Part 6 — Explain every import and function in Program 3

## 12. `import numpy as np`

```python
import numpy as np
```

- `import` brings a library into the program.
- `numpy` is used for numerical data.
- `as np` gives it a short nickname.

Instead of writing `numpy.array()`, we can write `np.array()`.

## 13. `np.array()`

```python
X = np.array([
    [155, 48],
    [160, 52]
], dtype=float)
```

Converts the values into a NumPy array.

Each inner list represents one customer:

- First value = height
- Second value = weight

`dtype=float` means store the numbers as decimal-capable numeric values.

## 14. `X` and `y`

```python
X = np.array([...])
y = np.array(["M", "M", "L", "L"])
```

- X = customer measurements.
- y = known T-shirt sizes.

Every row in X must match the corresponding label in y.

Think of X as the customer details and y as the answer key.

## 15. `make_pipeline()`

```python
model = make_pipeline(
    StandardScaler(),
    KNeighborsClassifier(n_neighbors=3)
)
```

Connects preprocessing and prediction into one workflow.

The steps run in this order:

1. StandardScaler
2. KNeighborsClassifier

The pipeline makes sure new customer data receives the same preprocessing as the training data.

## 16. `StandardScaler()`

```python
StandardScaler()
```

Standardizes height and weight so that their scales are comparable.

It uses:

`scaled value = (original value - mean) / standard deviation`

In symbols:

`z = (x - μ) / σ`

- x = original value
- μ = mean of the training feature
- σ = standard deviation of the training feature

The scaler learns these values from training data and reuses them for new customer data.

Why is this useful?

Without scaling, the height differences could have more influence on Euclidean distance simply because height values are numerically larger than weight values.

Scaling helps both features contribute on a more comparable basis.

## 17. `KNeighborsClassifier()`

```python
KNeighborsClassifier(n_neighbors=3)
```

Creates the KNN classification algorithm.

- `KNeighborsClassifier` means KNN used for predicting categories.
- `n_neighbors=3` means use the three nearest training examples to vote.

The algorithm uses distance and majority voting.

KNN is often called a **lazy learner** because it does not learn a compact set of weights during `fit()` like Logistic Regression. It retains the training examples and uses them when a prediction is requested.

## 18. `model.fit(X, y)`

```python
model.fit(X, y)
```

Makes the model ready using known examples.

Because we created a pipeline, the steps are:

1. StandardScaler learns the feature means and standard deviations.
2. It transforms the training feature values.
3. KNN stores the transformed training examples and their labels.

KNN does not train weights and bias like Logistic Regression.

## 19. `input()`

```python
height = input("Enter height in cm: ")
```

Asks the user to type a value.

Python initially receives the answer as text.

## 20. `float()`

```python
height = float(input("Enter height in cm: "))
```

Converts the typed text into a numeric value.

For example, text `"170"` becomes the number `170.0`.

## 21. Why `np.array([[height, weight]])`?

```python
new_customer = np.array([[height, weight]])
```

The model expects a two-dimensional structure:

- Rows = customers
- Columns = features

One new customer still needs one row containing two feature values.

Correct:

```python
[[170, 66]]
```

## 22. `model.predict()`

```python
prediction = model.predict(new_customer)[0]
```

Asks the trained KNN workflow to predict the customer's size.

Behind the scenes:

1. The pipeline scales the new customer's values.
2. KNN calculates distances to the stored training examples.
3. It identifies the three nearest examples.
4. It counts their labels.
5. It returns the majority class.

`[0]` takes the first prediction from the returned array.

## 23. `model.predict_proba()`

```python
probabilities = model.predict_proba(new_customer)[0]
```

Returns the fraction of neighbour votes for each class in the standard uniform-voting setup.

For example, if the three nearest neighbours are:

- M
- M
- L

Then:

- M = 2/3 = 66.67%
- L = 1/3 = 33.33%

These are neighbour vote proportions, not necessarily calibrated real-world probabilities.

## 24. `model.classes_`

```python
class_labels = model.classes_
```

Tells us the order of the class labels used in the probability output.

For this example, the labels will normally be:

```python
["L", "M"]
```

Do not assume that the first probability always belongs to M. Check the class order.

## 25. `zip()`

```python
for label, probability in zip(class_labels, probabilities):
    print(label, probability)
```

Pairs each class label with its corresponding probability.

Example:

```text
L -> 0.33
M -> 0.67
```

`zip()` allows us to read these pairs together.

## 26. `model.named_steps`

```python
scaler = model.named_steps["standardscaler"]
knn = model.named_steps["kneighborsclassifier"]
```

A pipeline stores its individual steps with names.

`named_steps` lets us access a particular step.

Here:

- `standardscaler` gives us the scaler.
- `kneighborsclassifier` gives us the KNN estimator.

The names are generated from the step class names in this pipeline.

## 27. `transform()` and `kneighbors()`

```python
scaled_customer = scaler.transform(new_customer)
distances, indices = knn.kneighbors(scaled_customer)
```

`transform()` applies the already learned scaling to the new customer.

`kneighbors()` finds the nearest training examples.

It returns:

- `distances`: How far each neighbour is from the new customer.
- `indices`: Which training rows those neighbours came from.

The indices allow us to display the original height, weight and label of each neighbour.

## 28. `enumerate()` is not required here

The project uses `zip()` to go through the returned distances and indices together. This keeps the code readable.

---

# Part 7 — Complete flow of Program 3

```text
START
  |
  v
Import NumPy and Scikit-learn
  |
  v
Create X: known customer measurements
  |
  v
Create y: known T-shirt sizes
  |
  v
Create pipeline
  |
  +--> StandardScaler
  |
  +--> KNeighborsClassifier (K = 3)
  |
  v
model.fit(X, y)
  |
  +--> Learn scaling information
  |
  +--> Scale training measurements
  |
  +--> Store scaled examples and labels in KNN
  |
  v
Ask user for height and weight
  |
  v
Convert input into numbers
  |
  v
Create 2D array for one customer
  |
  v
model.predict()
  |
  +--> Scale new customer
  |
  +--> Calculate distances
  |
  +--> Find 3 nearest neighbours
  |
  +--> Majority vote
  |
  v
Return M or L
  |
  v
Display neighbour vote proportions
  |
  v
Display nearest training examples
  |
  v
END
```

---

# Part 8 — Compare the three programs

| Concept | Program 1 | Program 2 | Program 3 |
|---|---|---|---|
| Decision method | if/else rules | Distance + voting | KNN library |
| Uses examples | No | Yes | Yes |
| Calculates distance | No | Yes, manually | Yes, internally |
| Uses K neighbours | No | Yes | Yes |
| Majority voting | No | Manual | Internal |
| Scales features | No | No | Yes |
| Uses Scikit-learn | No | No | Yes |

## The most important transition

Ask the learner:

**Program 1 already predicts M or L. Why do we need KNN?**

Answer:

Program 1 follows fixed rules written by us. Program 2 compares a new customer with known examples and uses nearby customers to vote. Program 3 performs that KNN process using Scikit-learn.

KNN does not need us to write a fixed height/weight rule.

---

# Part 9 — Practice activities

## Activity 1: Change K

In Program 3, change:

```python
KNeighborsClassifier(n_neighbors=3)
```

Try:

```python
KNeighborsClassifier(n_neighbors=1)
```

Then:

```python
KNeighborsClassifier(n_neighbors=5)
```

Ask:

- Did the prediction change?
- Did the neighbour vote proportions change?
- Why might a larger K give a different result?

## Activity 2: Try different customers

Try these inputs:

| Height | Weight |
|---:|---:|
| 160 | 52 |
| 170 | 66 |
| 178 | 78 |
| 188 | 92 |

Ask the student to predict the likely result before running the program.

## Activity 3: Add a new feature

Discuss whether adding chest measurement could improve the size suggestion.

Ask:

- What needs to change in X?
- What needs to be provided for a new customer?
- Why should the feature also be scaled?

Do not add the feature until the learner understands the original two-feature version.

## Activity 4: Understand a tie

What happens if K is 4 and the nearest neighbours vote:

- M = 2
- L = 2

The simple majority is tied. Scikit-learn has a tie-breaking behaviour, so do not assume a tie always produces a special "Tie" label.

For teaching, an odd K such as 3 or 5 often makes a simple two-class tie less likely.

---

# Part 10 — What the learner should remember

| Term | Simple meaning |
|---|---|
| KNN | Predict using nearby examples |
| K | Number of neighbours to consider |
| Neighbour | A known example |
| Distance | How close two examples are |
| Euclidean distance | Straight-line distance |
| Majority voting | Most common neighbour label wins |
| Feature | Input information |
| Label | Correct category |
| StandardScaler | Makes feature scales comparable |
| `fit()` | Stores/prepares the training examples |
| `predict()` | Predicts a category |
| `predict_proba()` | Returns neighbour vote proportions |
| `kneighbors()` | Finds the nearest training examples |
| Pipeline | Connects preprocessing and model steps |

## Final explanation the learner should be able to give

"KNN means K-Nearest Neighbours. We give the algorithm examples with known labels. When a new customer arrives, it calculates the distance between that customer and the known examples. It selects K nearest customers and checks their sizes. The most common size among those neighbours becomes the prediction."

---

# Important limitations

This project uses only eight invented examples. It is for learning the algorithm, not for making actual clothing-size decisions.

The dataset is very small and labels are deliberately separated for easy demonstration. A real project needs more representative examples, appropriate measurements, validation, and careful selection of K.

Program 2 uses raw distance to make the formula easy to understand. Because height and weight have different scales, Program 3 standardizes the features before calculating neighbours.

For a real evaluation, split the data into training and test sets. Fit the scaler and KNN only on training data, then evaluate on unseen test data. A pipeline helps prevent scaling leakage when used correctly.

**Final takeaway:** KNN does not learn a formula of weights and bias. It keeps known examples, measures which examples are nearest to a new input, and predicts using their labels.
