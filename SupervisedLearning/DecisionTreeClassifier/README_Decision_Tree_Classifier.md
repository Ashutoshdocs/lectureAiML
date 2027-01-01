# LEVEL 3 — Decision Tree Classifier with Scikit-learn

## Complete Teaching Guide: From Raw Data to a Trained Model

This practical explains how a real Decision Tree Classifier learns questions from examples and predicts whether a student will **PASS** or **FAIL**.

It connects the manual examples of split thresholds and Gini impurity to the Python program `03_sklearn_decision_tree.py`.

---

## 1. Learning Objectives

By the end of this practical, you should be able to:

1. Explain what a Decision Tree is.
2. Identify features (`X`) and labels (`y`).
3. Explain how a tree tests possible split thresholds.
4. Understand Gini impurity and weighted Gini.
5. Explain what `fit()` learns.
6. Read the questions printed by `export_text()`.
7. Make predictions using `predict()`.
8. Understand probability estimates from `predict_proba()`.
9. Identify the leaf reached by a prediction.
10. Visualize a trained tree using `plot_tree()`.

---

## 2. What Is a Decision Tree?

A Decision Tree is a supervised machine-learning algorithm. It learns a sequence of questions from labelled examples.

For example:

```text
                 study_hours <= 3.5?
                    /          \
                  Yes           No
                 FAIL          PASS
```

A new student's values are passed through the questions from the top of the tree down to a final answer.

### Important Terms

| Term | Meaning |
|---|---|
| Root node | The first question in the tree |
| Decision node | A question that divides the data |
| Branch | The outcome of a question |
| Leaf node | The final node containing a prediction |
| Splitting | Dividing a group into smaller groups |
| Depth | Number of decision levels from the root |
| Pruning | Simplifying a tree by limiting or removing branches |

A tree can use several features, such as study hours, attendance, and previous marks.

---

## 3. Understand the Dataset

Our program contains 10 student examples. Each row represents one student.

| Feature | Meaning | Example |
|---|---|---:|
| `study_hours` | Hours studied per day | 4 |
| `attendance` | Attendance percentage | 75 |
| `previous_marks` | Marks in a previous exam | 60 |
| `y` / result | Actual result: 0 = FAIL, 1 = PASS | 1 |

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
    [7, 95, 90],
    [2, 90, 80],
    [6, 50, 70]
], dtype=float)
```

The order of columns is important:

| Column | Feature |
|---:|---|
| 1 | `study_hours` |
| 2 | `attendance` |
| 3 | `previous_marks` |

Each inner list represents one student's input values.

### Target Labels (`y`)

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
```

- `0` means FAIL.
- `1` means PASS.

Each label belongs to the row at the same position in `X`.

**Remember:** `X` contains the input information. `y` contains the correct answers that the model learns to predict.

---

## 4. How Does the Algorithm Create a Question?

Suppose a node contains the following examples:

| Study Hours | Result |
|---:|---|
| 1 | FAIL |
| 2 | FAIL |
| 3 | FAIL |
| 4 | PASS |
| 5 | PASS |
| 6 | PASS |

The algorithm sorts the distinct feature values and considers candidate boundaries between adjacent values.

### Calculate Candidate Thresholds

The formula is:

$$
Threshold = \frac{Value_1 + Value_2}{2}
$$

| Adjacent Values | Calculation | Threshold |
|---|---|---:|
| 1 and 2 | (1 + 2) / 2 | 1.5 |
| 2 and 3 | (2 + 3) / 2 | 2.5 |
| 3 and 4 | (3 + 4) / 2 | 3.5 |
| 4 and 5 | (4 + 5) / 2 | 4.5 |
| 5 and 6 | (5 + 6) / 2 | 5.5 |

The algorithm tests these candidate thresholds.

For each threshold:

- Left group contains values less than or equal to the threshold.
- Right group contains values greater than the threshold.
- The algorithm measures how mixed the resulting groups are.

### Example: Threshold = 3.5

```text
             Study Hours <= 3.5?
                   /       \
                 YES        NO
                  |          |
              1, 2, 3      4, 5, 6
                FAIL        PASS
```

The number 3.5 is a boundary calculated from the training values. It does not need to be an actual value in the dataset.

Scikit-learn searches candidate thresholds efficiently inside the implementation. The midpoint method is a useful way to understand the basic idea for numerical features.

---

## 5. Gini Impurity — Measuring How Mixed a Group Is

Gini impurity measures how mixed the classes are in a node.

The general formula is:

$$
Gini = 1 - \sum_{i=1}^{n} P_i^2
$$

Where:

- $P_i$ = proportion of examples belonging to class $i$.
- $n$ = number of classes.

For two classes, PASS and FAIL:

$$
Gini = 1 - (P_{PASS}^2 + P_{FAIL}^2)
$$

### Example A: A Mixed Group

Suppose a group contains:

- 3 PASS
- 3 FAIL
- Total = 6 students

Calculate the class proportions:

$$
P_{PASS} = \frac{3}{6} = 0.5
$$

$$
P_{FAIL} = \frac{3}{6} = 0.5
$$

Substitute the values into the Gini formula:

$$
Gini = 1 - (0.5^2 + 0.5^2)
$$

$$
Gini = 1 - (0.25 + 0.25)
$$

$$
\boxed{Gini = 0.5}
$$

### Example B: A Pure Group

Suppose a group contains:

- 3 FAIL
- 0 PASS

Then:

$$
P_{FAIL} = 1
$$

$$
P_{PASS} = 0
$$

Therefore:

$$
Gini = 1 - (1^2 + 0^2)
$$

$$
\boxed{Gini = 0}
$$

A Gini value of zero means the node contains only one class. Lower impurity means a purer group.

---

## 6. Weighted Gini After a Split

A split creates child groups. Their impurity is combined according to the number of examples in each group.

The formula is:

$$
Gini_{split} =
\frac{N_{left}}{N_{total}} \times Gini_{left}
+
\frac{N_{right}}{N_{total}} \times Gini_{right}
$$

Where:

- $N_{left}$ = number of examples in the left group.
- $N_{right}$ = number of examples in the right group.
- $N_{total}$ = total number of examples.
- $Gini_{left}$ = impurity of the left group.
- $Gini_{right}$ = impurity of the right group.

### Calculate Weighted Gini for Threshold 3.5

Left group:

- 3 FAIL
- 0 PASS
- Gini = 0

Right group:

- 3 PASS
- 0 FAIL
- Gini = 0

Substitute:

$$
Gini_{split} =
\frac{3}{6}(0) + \frac{3}{6}(0)
$$

$$
\boxed{Gini_{split} = 0}
$$

This is a perfect split for this small example.

The algorithm compares candidate splits and prefers the split that produces the greatest impurity reduction.

---

## 7. What Happens in Our Actual 10-Row Project?

Our actual program uses three features:

1. `study_hours`
2. `attendance`
3. `previous_marks`

At each node, the classifier evaluates possible splits across the available features and chooses a split that gives the best impurity reduction under its settings.

The first question might use study hours, attendance, or previous marks. We should not guess the learned question before running the program.

The dataset deliberately includes examples that do not follow a simple one-feature rule:

- `[2, 90, 80]` is labelled PASS despite only 2 study hours.
- `[6, 50, 70]` is labelled FAIL despite 6 study hours.

These examples help demonstrate why the model may need more than one feature.

---

## 8. Install and Run the Project

### Requirements

- Python 3
- NumPy
- Scikit-learn
- Matplotlib

Install the libraries:

```bash
python -m pip install numpy scikit-learn matplotlib
```

Run the program:

```bash
python 03_sklearn_decision_tree.py
```

Example input:

```text
Study hours per day: 5
Attendance percentage: 80
Previous marks (0-100): 65
```

The program prints:

- Predicted result: PASS or FAIL.
- Probability estimate for each class.
- Leaf node ID reached by the student.

It also saves the tree diagram as:

```text
decision_tree.png
```

---

## 9. Understand the Python Program Step by Step

### Step 1 — Import Libraries

```python
import numpy as np
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree
import matplotlib.pyplot as plt
```

| Library / Function | Purpose |
|---|---|
| `numpy` | Stores data in numerical arrays |
| `DecisionTreeClassifier` | Creates a Decision Tree classification model |
| `export_text` | Prints the learned tree as readable text |
| `plot_tree` | Draws the trained tree |
| `matplotlib.pyplot` | Creates and saves the diagram |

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
    [7, 95, 90],
    [2, 90, 80],
    [6, 50, 70]
], dtype=float)
```

- `np.array()` creates a NumPy array.
- Each inner list represents one student.
- `dtype=float` stores the values as floating-point numbers.

### Step 3 — Create the Target Labels

```python
y = np.array([0, 0, 0, 0, 1, 1, 1, 1, 1, 0])
```

- `0` means FAIL.
- `1` means PASS.
- Each label corresponds to the row at the same position in `X`.

This is supervised learning because the training examples include the correct answers.

### Step 4 — Create the Model

```python
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)
```

`DecisionTreeClassifier()` creates the model object. It has not learned from our examples yet.

| Parameter | Meaning |
|---|---|
| `criterion="gini"` | Uses Gini impurity to evaluate split quality |
| `max_depth=3` | Allows at most three decision levels from root to leaf |
| `random_state=42` | Makes randomized parts of training reproducible |

Other useful parameters:

| Parameter | Purpose |
|---|---|
| `criterion="entropy"` | Uses entropy to evaluate split quality |
| `max_depth` | Limits how deep the tree can grow |
| `min_samples_split` | Minimum number of samples required to split a node |
| `min_samples_leaf` | Minimum number of samples required in a leaf |
| `random_state` | Controls randomness for reproducibility |

### Step 5 — Train the Model Using `fit()`

```python
model.fit(X, y)
```

This is the learning step.

In simple language:

1. The model looks at the feature values in `X`.
2. It looks at the correct labels in `y`.
3. It searches for useful questions that divide the examples.
4. It scores candidate splits using Gini impurity.
5. It continues creating child nodes while the stopping rules allow it.
6. It stores the learned decision tree inside `model`.

`fit()` does not create a human-written rule such as "more study hours always means PASS". It learns splits that best fit the supplied training examples under the selected settings.

### Step 6 — Give Names to the Columns

```python
feature_names = ["study_hours", "attendance", "previous_marks"]
```

These names make the printed tree and diagram understandable.

Their order must match the columns in `X`.

### Step 7 — Print the Learned Questions

```python
print(export_text(model, feature_names=feature_names))
```

`export_text()` converts the trained tree into readable text.

You may see questions similar to:

```text
|--- attendance <= ...
|   |--- previous_marks <= ...
|   |   |--- class: ...
```

The exact questions and threshold values are learned from the dataset. They may change when you change the data or model settings.

How to read the output:

- `feature <= number` is a decision question.
- Indentation represents deeper levels of the tree.
- A `class` line identifies the predicted class at a leaf.

### Step 8 — Collect a New Student's Values

```python
study_hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
previous_marks = float(input("Previous marks (0-100): "))
```

- `input()` reads text entered by the user.
- `float()` converts that text into a number.

Create the input array:

```python
new_student = np.array([[study_hours, attendance, previous_marks]])
```

Why are there two square brackets?

Scikit-learn expects a two-dimensional input structure:

```text
[
    [study_hours, attendance, previous_marks]
]
```

The outer list represents the collection of students. The inner list represents one student's three features.

Even when predicting one student, the input must be two-dimensional.

### Step 9 — Predict PASS or FAIL

```python
prediction = model.predict(new_student)[0]
```

- `predict()` sends the new row through the learned questions.
- The row reaches a leaf.
- The leaf supplies the predicted class.
- `[0]` takes the first prediction because we supplied one student.

```python
print("Prediction:", "PASS" if prediction == 1 else "FAIL")
```

This is a Python conditional expression:

- If `prediction == 1`, print PASS.
- Otherwise, print FAIL.

### Step 10 — Get Probability Estimates

```python
probabilities = model.predict_proba(new_student)[0]
```

`predict_proba()` returns an estimated probability for each class, in the order shown by `model.classes_`.

```python
for class_label, probability in zip(model.classes_, probabilities):
    name = "PASS" if class_label == 1 else "FAIL"
    print(f"Probability estimate for {name}: {probability:.2%}")
```

Explanation:

- `model.classes_` contains the class labels known to the model.
- `zip()` pairs each class label with its probability.
- `:.2%` formats a number as a percentage with two decimal places.

**Important:** A Decision Tree's probability estimates are based on the class proportions of the training samples in the reached leaf. For example, if a leaf contains 8 PASS and 2 FAIL training examples, the estimates are 80% PASS and 20% FAIL.

These are not automatically calibrated probabilities or guarantees about a student's real-world chance of passing.

### Step 11 — Find the Reached Leaf

```python
print("Leaf node ID:", model.apply(new_student)[0])
```

`apply()` returns the ID of the leaf node reached by each supplied row.

This is useful when teaching how a prediction travels through the tree.

### Step 12 — Draw and Save the Tree

```python
plt.figure(figsize=(14, 8))

plot_tree(
    model,
    feature_names=feature_names,
    class_names=["FAIL", "PASS"],
    filled=True,
    rounded=True
)

plt.title("Decision Tree: Student PASS / FAIL")
plt.tight_layout()
plt.savefig("decision_tree.png", dpi=150)
```

| Function / Argument | Meaning |
|---|---|
| `plt.figure(figsize=(14, 8))` | Creates a large drawing area |
| `plot_tree()` | Draws the trained tree |
| `feature_names` | Displays meaningful feature names |
| `class_names` | Maps class 0 to FAIL and class 1 to PASS |
| `filled=True` | Colours nodes to show class composition |
| `rounded=True` | Uses rounded node boxes |
| `plt.title()` | Adds a title |
| `plt.tight_layout()` | Adjusts spacing |
| `plt.savefig()` | Saves the diagram as a PNG file |
| `dpi=150` | Sets image resolution |

The program saves `decision_tree.png` in the current working directory. It does not call `plt.show()`, so a plot window may not open automatically.

---

## 10. How to Read a Node in the Diagram

A plotted node commonly displays:

| Item | Meaning |
|---|---|
| Question | Feature and threshold used to split the node |
| `gini` | Impurity of the samples at that node |
| `samples` | Number of training rows reaching the node |
| `value` | Class counts at that node, in the model's class order |
| `class` | Class predicted at that node |

For example, a hypothetical node might show:

```text
attendance <= 70.0
gini = 0.32
samples = 5
value = [4, 1]
class = FAIL
```

This means five training examples reached that node: four FAIL and one PASS. The majority class is FAIL.

The values above are only an illustration. Your actual diagram will show values learned from the project's data.

---

## 11. Why Do We Set `max_depth=3`?

If a tree grows too deep, it can create very specific rules that fit the training data but perform poorly on new students. This is called **overfitting**.

A depth limit makes the tree simpler and easier to explain. However, a tree that is too small may fail to learn important patterns. This is called **underfitting**.

Try changing:

```python
max_depth=3
```

to:

```python
max_depth=1
```

Then try:

```python
max_depth=5
```

Compare the number of questions and the resulting predictions.

A deeper tree is not automatically a better tree.

---

## 12. Gini Versus Entropy

A Decision Tree can use different measures to evaluate a split.

### Entropy

Entropy measures uncertainty in a group:

$$
Entropy = -\sum_{i=1}^{n} P_i \log_2(P_i)
$$

Where:

- $P_i$ = proportion of examples belonging to class $i$.
- $n$ = number of classes.

### Information Gain

Information gain measures the reduction in entropy after splitting:

$$
Information\ Gain =
Entropy_{parent} - Entropy_{children}
$$

To try entropy, change:

```python
criterion="gini"
```

to:

```python
criterion="entropy"
```

Both Gini and entropy are common classification criteria. They can sometimes choose different splits.

---

## 13. Classroom Experiments

Run the program several times with different inputs.

| Experiment | Study Hours | Attendance | Previous Marks |
|---|---:|---:|---:|
| A | 5 | 80 | 65 |
| B | 2 | 90 | 80 |
| C | 6 | 50 | 70 |
| D | 3 | 65 | 45 |
| E | 7 | 95 | 90 |

Ask students:

1. Which feature is used in the root question?
2. What threshold did the model learn?
3. How many levels does the tree have?
4. Which leaf does each test student reach?
5. Does changing one input change the path?
6. What changes when `max_depth` changes?
7. What changes when `criterion` changes?

Do not tell students the prediction before running the model. Let them follow the printed questions and inspect the result.

---

## 14. Limitations of This Teaching Dataset

This is a small, manually created dataset for learning the algorithm. It is not a scientifically validated student-performance model.

- Ten rows are far too few for reliable real-world predictions.
- The labels are supplied by us; the model learns patterns in those labels.
- The model may memorize patterns in a small dataset.
- A real project needs more representative data, careful evaluation, and checks for bias and data quality.
- Do not use this demonstration to make real academic decisions about students.

For a more realistic evaluation, split a larger dataset into training and test sets. Measure performance on examples that were not used for training.

---

## 15. Important Terms — Quick Revision

| Term | Simple Meaning |
|---|---|
| Supervised learning | Learning from examples that include correct answers |
| Feature | Input information used to make a prediction |
| Label / target | Correct answer the model learns to predict |
| Root | First question |
| Split threshold | Number used as a boundary in a question |
| Gini impurity | Measure of how mixed a node is |
| Weighted Gini | Combined impurity of child groups, weighted by group size |
| Internal node | A node that asks another question |
| Leaf | Final node that gives a prediction |
| `fit()` | Learns the tree from training examples |
| `predict()` | Predicts the class for new input |
| `predict_proba()` | Returns class-proportion-based probability estimates |
| `apply()` | Returns the leaf ID reached by each input |
| `max_depth` | Maximum allowed depth of the tree |
| Overfitting | Learning the training examples too specifically |
| Pruning | Simplifying a tree by limiting or removing branches |

---

## 16. Complete Flow to Remember

```text
Training examples (X) + correct answers (y)
                    |
                    v
       DecisionTreeClassifier(...)
                    |
                    v
                model.fit()
                    |
                    v
      Search for useful feature thresholds
                    |
                    v
       Score splits using Gini impurity
                    |
                    v
       Build branches until stopping rules
                    |
                    v
             Trained decision tree
                    |
          +---------+----------+
          |                    |
          v                    v
     export_text()          plot_tree()
   Read the questions      Draw the tree
          |
          v
    New student values
          |
          v
      model.predict()
          |
          v
       PASS or FAIL
```

### One-Line Teaching Summary

A Decision Tree learns a series of feature-based questions by comparing possible splits and choosing splits that make the resulting groups purer. It then follows those learned questions to predict the class of a new example.
