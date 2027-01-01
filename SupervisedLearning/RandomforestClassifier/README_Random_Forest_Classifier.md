# LEVEL 3 — Random Forest Classifier with Scikit-learn

## Complete Teaching Guide: From One Decision Tree to a Forest of Trees

This practical explains how a real Random Forest Classifier combines multiple Decision Trees to predict whether a student will **PASS** or **FAIL**.

It follows the Python program `03_sklearn_random_forest.py` and explains the dataset, bootstrap sampling, tree voting, probability estimates, and feature importance.

---

## 1. Learning Objectives

By the end of this practical, you should be able to:

1. Explain what a Random Forest is.
2. Understand how Random Forest builds multiple Decision Trees.
3. Identify features (`X`) and labels (`y`).
4. Understand bootstrap sampling.
5. Explain why each tree may learn a different pattern.
6. Understand majority voting.
7. Explain `n_estimators`, `max_depth`, and `random_state`.
8. Use `fit()`, `predict()`, and `predict_proba()`.
9. Inspect individual tree predictions.
10. Understand feature importance and its limitations.
11. Compare Random Forest with a single Decision Tree.

---

## 2. What Is a Random Forest?

Random Forest is a supervised machine-learning algorithm used for classification and regression.

It creates multiple Decision Trees and combines their predictions.

In this project, the goal is to predict whether a student will:

- `0` = FAIL
- `1` = PASS

The model uses three input features:

- Study hours per day.
- Attendance percentage.
- Previous exam marks.

### Basic Idea

A single Decision Tree makes a prediction using its own learned questions.

A Random Forest creates several Decision Trees. Each tree makes a prediction, and the forest combines their votes.

```text
                 Student Information
                         |
             +-----------+-----------+
             |           |           |
             v           v           v
           Tree 1      Tree 2      Tree 3
             |           |           |
             v           v           v
            PASS        FAIL        PASS
             |           |           |
             +-----------+-----------+
                         |
                         v
                   Majority Voting
                         |
                         v
                    Final PASS
```

The important idea is:

> Instead of trusting only one Decision Tree, Random Forest combines the predictions of many trees.

---

## 3. Understand the Dataset

Our program contains 10 student examples.

| Student | Study Hours | Attendance | Previous Marks | Result |
|---|---:|---:|---:|---|
| A | 1 | 45 | 25 | FAIL |
| B | 2 | 60 | 32 | FAIL |
| C | 2 | 70 | 38 | FAIL |
| D | 3 | 75 | 45 | PASS |
| E | 4 | 80 | 52 | PASS |
| F | 5 | 85 | 60 | PASS |
| G | 6 | 90 | 68 | PASS |
| H | 3 | 55 | 30 | FAIL |
| I | 5 | 65 | 48 | PASS |
| J | 7 | 95 | 80 | PASS |

### Feature Matrix (`X`)

```python
X = np.array([
    [1, 45, 25],
    [2, 60, 32],
    [2, 70, 38],
    [3, 75, 45],
    [4, 80, 52],
    [5, 85, 60],
    [6, 90, 68],
    [3, 55, 30],
    [5, 65, 48],
    [7, 95, 80],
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
y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label belongs to the row at the same position in `X`.

**Remember:** `X` contains the student information. `y` contains the correct answers that the model learns to predict.

---

## 4. How Does a Single Decision Tree Work?

Before understanding Random Forest, remember how one Decision Tree works.

A Decision Tree:

1. Looks at the training examples.
2. Tests possible questions about features.
3. Evaluates candidate splits using a criterion such as Gini impurity.
4. Selects useful splits.
5. Creates branches and leaf nodes.
6. Predicts a class by following the learned questions.

Example:

```text
              attendance <= 70?
                 /       \
               YES        NO
                |          |
              FAIL        PASS
```

This is only an illustrative tree. The actual questions are learned from the training data.

A Random Forest uses multiple Decision Trees instead of relying on only one.

---

## 5. Why Do We Need Multiple Decision Trees?

A single Decision Tree can be sensitive to the training data.

A small change in the training examples can sometimes create a different tree.

This can make a single tree unstable.

Random Forest reduces reliance on one particular tree by combining many trees.

### Example: Three Trees

Suppose three trees predict:

| Tree | Prediction |
|---|---|
| Tree 1 | PASS |
| Tree 2 | FAIL |
| Tree 3 | PASS |

Vote count:

| Class | Votes |
|---|---:|
| PASS | 2 |
| FAIL | 1 |

Final prediction:

```text
PASS
```

The forest selects the class receiving the most votes.

For five trees, a possible result could be:

```text
Tree 1: PASS
Tree 2: PASS
Tree 3: FAIL
Tree 4: PASS
Tree 5: FAIL
```

PASS receives 3 votes and FAIL receives 2 votes.

Final prediction = PASS.

---

## 6. What Is Bootstrap Sampling?

Bootstrap sampling is one of the important ideas behind Random Forest.

Each tree is trained using a sample of the original training rows selected **with replacement**.

With replacement means that after a row is selected, it can be selected again.

Some original rows may appear multiple times in a bootstrap sample. Other rows may not appear in that sample at all.

### Small Example

Suppose the original training rows are:

```text
A, B, C, D, E
```

One possible bootstrap sample could be:

```text
A, B, B, D, E
```

Another tree may receive:

```text
A, C, C, D, D
```

Notice:

- Some rows are repeated.
- Some rows are missing.
- Different trees can receive different samples.

This helps the trees learn from slightly different versions of the training data.

### Bootstrap Sampling in Our Code

```python
model = RandomForestClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42,
    bootstrap=True
)
```

The setting:

```python
bootstrap=True
```

enables bootstrap sampling for the trees.

Scikit-learn normally draws bootstrap samples of the training set size when `max_samples` is not specified.

---

## 7. How Does Random Forest Add More Randomness?

Random Forest uses more than one source of variation.

### 1. Bootstrap Sampling

Different trees can be trained on different bootstrap samples of the training rows.

### 2. Random Feature Selection at Each Split

At a decision-tree split, Random Forest considers a selected subset of features rather than necessarily considering every available feature.

For classification, scikit-learn's default is `max_features="sqrt"`.

Our dataset has three features, so the default feature-selection setting is approximately:

$$
max\_features = \sqrt{3}
$$

$$
\sqrt{3} \approx 1.732
$$

The implementation uses an integer number of features at each split; for this default setting with three features, that is one feature to start the search.

This introduces variation between trees.

**Important:** The selected feature subset is considered at each split. The tree may inspect additional features if needed to find a valid split.

### Why Is This Useful?

If every tree were identical, combining their predictions would provide little benefit.

Bootstrap samples and random feature selection help create diversity between trees.

A forest often performs better than one unstable tree, although this is not guaranteed for every dataset.

---

## 8. Understand the Important Parameters

Our model is created using:

```python
model = RandomForestClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42,
    bootstrap=True
)
```

### `n_estimators=5`

This controls the number of Decision Trees in the forest.

```python
n_estimators=5
```

Means:

```text
Create 5 Decision Trees.
```

If we change it to:

```python
n_estimators=100
```

The forest will create 100 trees.

More trees can improve stability, but they also require more memory and computation.

### `max_depth=3`

This limits the maximum depth of each individual Decision Tree.

```python
max_depth=3
```

Means each tree can have at most three decision levels from its root to a leaf.

Why limit depth?

- Keeps trees smaller.
- Helps control overfitting.
- Makes the model easier to demonstrate.

### `random_state=42`

This controls randomness so that the demonstration can be reproduced with the same data and settings.

It helps make the bootstrap samples and random feature-selection process repeatable.

The value 42 is simply a commonly used example. It has no special mathematical meaning.

### `bootstrap=True`

This enables bootstrap sampling.

Each tree can be trained on a sample of the training rows selected with replacement.

### Other Useful Parameters

| Parameter | Purpose |
|---|---|
| `n_estimators` | Number of trees |
| `max_depth` | Maximum depth of each tree |
| `min_samples_split` | Minimum samples required to split a node |
| `min_samples_leaf` | Minimum samples required in a leaf |
| `max_features` | Number of features considered when searching for a split |
| `bootstrap` | Whether bootstrap samples are used |
| `random_state` | Controls randomness for reproducibility |

---

## 9. How Does Random Forest Make the Final Prediction?

For classification, each tree predicts a class.

The forest combines the individual tree predictions using voting.

The final class is the class with the most votes.

For two classes:

$$
Prediction = Mode(Tree_1, Tree_2, \ldots, Tree_n)
$$

Where:

- $Tree_i$ is the class predicted by tree $i$.
- $n$ is the number of trees.
- `Mode` is the most frequently occurring class.

### Example

Suppose five trees vote:

```text
PASS, PASS, FAIL, PASS, FAIL
```

Then:

$$
Votes_{PASS} = 3
$$

$$
Votes_{FAIL} = 2
$$

Therefore:

$$
\boxed{Prediction = PASS}
$$

This is called majority voting.

---

## 10. How Does `predict_proba()` Work?

The forest can also provide class probability estimates.

For a Random Forest classifier, these estimates are based on the average class probabilities of the individual trees.

For the default classification trees, each tree's class probability at a leaf is based on the class proportions of the training samples reaching that leaf.

The forest averages these tree-level estimates.

Conceptually:

$$
P(class) =
\frac{1}{N}
\sum_{i=1}^{N} P_i(class)
$$

Where:

- $N$ = number of trees.
- $P_i(class)$ = probability estimate from tree $i$ for that class.

In a simple case where every tree gives a pure class vote, this is equivalent to the proportion of trees voting for that class.

For example, if 3 out of 5 trees vote PASS:

$$
P(PASS) = \frac{3}{5} = 0.60
$$

$$
P(FAIL) = \frac{2}{5} = 0.40
$$

So the estimates are:

```text
PASS: 60%
FAIL: 40%
```

**Important:** Random Forest probability estimates are not automatically calibrated real-world probabilities. They are model estimates based on the fitted trees.

---

## 11. What Is Feature Importance?

Random Forest can estimate how useful each feature was for reducing impurity across the forest.

In our project, the features are:

1. Study hours.
2. Attendance.
3. Previous exam marks.

Scikit-learn provides:

```python
model.feature_importances_
```

The values are based on the total impurity reduction attributed to each feature across the fitted trees, with normalization.

Conceptually, a feature that contributes more to impurity reduction across the forest can receive a higher importance value.

### Example Output

```text
Feature importance:
study_hours: 0.250
attendance: 0.350
previous_marks: 0.400
```

These numbers are only an illustration. Your actual output will be calculated from the trained forest.

The values generally sum to 1 when the forest has splits that produce positive total importance.

### Important Warning

Feature importance does not prove that a feature causes the result.

For example, if previous marks receive the highest importance, it does not prove that previous marks cause a student to pass.

Feature importance can also be affected by:

- Correlated features.
- The number of possible split points.
- Dataset size and quality.
- The structure of the trained trees.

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
python 03_sklearn_random_forest.py
```

Example input:

```text
Study hours per day: 5
Attendance percentage: 80
Previous exam marks: 60
```

The program displays:

- Number of trained trees.
- Final forest prediction.
- Prediction from each individual tree.
- PASS and FAIL vote counts.
- Forest class probability estimates.
- Feature importance values.

---

## 13. Understand the Python Program Step by Step

### Step 1 — Import Libraries

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
```

| Library / Function | Purpose |
|---|---|
| `numpy` | Stores student data in numerical arrays |
| `RandomForestClassifier` | Creates the Random Forest classification model |

### Step 2 — Create the Feature Matrix

```python
X = np.array([
    [1, 45, 25],
    [2, 60, 32],
    [2, 70, 38],
    [3, 75, 45],
    [4, 80, 52],
    [5, 85, 60],
    [6, 90, 68],
    [3, 55, 30],
    [5, 65, 48],
    [7, 95, 80],
])
```

Each row represents one student.

The columns are:

1. Study hours per day.
2. Attendance percentage.
3. Previous exam marks.

`np.array()` converts the data into a NumPy array.

### Step 3 — Create the Target Labels

```python
y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1])
```

- `0` means FAIL.
- `1` means PASS.

Each label corresponds to the student at the same row position in `X`.

### Step 4 — Create the Random Forest Model

```python
model = RandomForestClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42,
    bootstrap=True
)
```

This creates a Random Forest with five Decision Trees.

Each tree has a maximum depth of three. Bootstrap sampling is enabled.

At this point, the forest has not yet been trained.

### Step 5 — Train the Forest Using `fit()`

```python
model.fit(X, y)
```

This is the training step.

Scikit-learn:

1. Creates bootstrap samples when bootstrap sampling is enabled.
2. Builds Decision Trees using the training data.
3. Uses random feature selection when searching for splits.
4. Applies the configured tree constraints.
5. Stores the trained trees inside the forest.

The trained trees are available through:

```python
model.estimators_
```

### Step 6 — Count the Trained Trees

```python
print("Number of trained trees:", len(model.estimators_))
```

- `model.estimators_` contains the fitted Decision Trees.
- `len()` counts the number of trees.

Because `n_estimators=5`, the expected count is 5.

### Step 7 — Collect a New Student's Information

```python
hours = float(input("\nStudy hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))
```

- `input()` reads the user's values.
- `float()` converts them into numerical values.

### Step 8 — Create the New Student Array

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

### Step 9 — Create a Class Name Dictionary

```python
names = {0: "FAIL", 1: "PASS"}
```

This dictionary converts numerical class labels into readable text.

For example:

```python
names[0]
```

Returns:

```text
FAIL
```

And:

```python
names[1]
```

Returns:

```text
PASS
```

### Step 10 — Predict Using the Complete Forest

```python
prediction = int(model.predict(new_student)[0])
print("\nFinal forest prediction:", names[prediction])
```

`predict()`:

1. Sends the new student through every tree.
2. Collects the individual tree predictions.
3. Combines the votes.
4. Returns the class selected by the forest.

`[0]` selects the first prediction because we supplied one student.

`int()` converts the returned class label into a standard Python integer.

### Step 11 — Inspect Individual Tree Votes

```python
tree_votes = []

for number, tree in enumerate(model.estimators_, start=1):
    vote = int(tree.predict(new_student)[0])
    tree_votes.append(vote)
    print(f"Tree {number} vote: {names[vote]}")
```

Explanation:

- `model.estimators_` gives access to the fitted trees.
- `enumerate()` provides a tree number and the tree itself.
- `start=1` makes numbering begin at 1 instead of 0.
- `tree.predict()` gets the prediction from one individual tree.
- `tree_votes.append()` stores the prediction in a list.
- `names[vote]` converts the class number into PASS or FAIL.

This makes the forest's voting process visible.

### Step 12 — Count PASS and FAIL Votes

```python
print("PASS votes:", tree_votes.count(1))
print("FAIL votes:", tree_votes.count(0))
```

`count()` counts how many times a value appears in a list.

For example:

```python
tree_votes = [1, 0, 1, 1, 0]
```

Then:

```python
tree_votes.count(1)
```

Returns 3.

And:

```python
tree_votes.count(0)
```

Returns 2.

### Step 13 — Get Forest Probability Estimates

```python
probabilities = model.predict_proba(new_student)[0]
```

`predict_proba()` returns a probability estimate for each class.

The class order is given by:

```python
model.classes_
```

The program displays the estimates:

```python
for class_id, probability in zip(model.classes_, probabilities):
    print(f"{names[int(class_id)]}: {probability:.0%}")
```

- `zip()` pairs each class ID with its probability.
- `int(class_id)` converts the label to an integer for the dictionary lookup.
- `:.0%` formats the probability as a percentage with no decimal places.

### Step 14 — Calculate Feature Importance

```python
model.feature_importances_
```

This returns the impurity-based feature importance values learned from the forest.

The program maps them to the feature names:

```python
for feature, importance in zip(
    ["study_hours", "attendance", "previous_marks"],
    model.feature_importances_
):
    print(f"{feature}: {importance:.3f}")
```

- `zip()` pairs each feature name with its importance.
- `:.3f` displays the importance with three decimal places.

Remember that feature importance is a measure of contribution to impurity reduction, not proof of cause and effect.

---

## 14. Random Forest vs Decision Tree

| Concept | Decision Tree | Random Forest |
|---|---|---|
| Number of trees | One | Multiple |
| Main idea | Learn questions and branches | Combine multiple Decision Trees |
| Training | Learns one tree | Learns a collection of trees |
| Prediction | Follows one tree | Combines tree predictions |
| Main parameters | `max_depth` | `n_estimators`, `max_depth` |
| Stability | Can be sensitive to training data | Often more stable due to aggregation |
| Explainability | Easier to inspect as one tree | More difficult to explain as a complete forest |
| Computation | Usually lower | Usually higher |

### Key Teaching Point

A Decision Tree makes one decision path.

A Random Forest collects predictions from multiple Decision Trees and combines them.

---

## 15. Classroom Experiments

Run the program using different student values.

| Experiment | Study Hours | Attendance | Previous Marks |
|---|---:|---:|---:|
| A | 2 | 60 | 32 |
| B | 5 | 85 | 60 |
| C | 7 | 95 | 80 |
| D | 3 | 55 | 30 |
| E | 4 | 80 | 52 |

Ask students:

1. How many trees are created?
2. What does each tree predict?
3. How many trees vote PASS?
4. How many trees vote FAIL?
5. How does the forest select its final prediction?
6. What happens if `n_estimators` changes from 5 to 100?
7. What happens if `max_depth` changes from 3 to 1?
8. What does `bootstrap=True` do?
9. Which feature receives the highest importance?
10. Does high feature importance prove causation?

### Experiment 1 — Change the Number of Trees

Change:

```python
n_estimators=5
```

To:

```python
n_estimators=100
```

Observe:

- The number of trained trees.
- The final prediction.
- The time required for training.
- The class probability estimates.

### Experiment 2 — Change Tree Depth

Change:

```python
max_depth=3
```

To:

```python
max_depth=1
```

Then try:

```python
max_depth=5
```

Compare the individual tree predictions and the final forest result.

### Experiment 3 — Disable Bootstrap Sampling

Change:

```python
bootstrap=True
```

To:

```python
bootstrap=False
```

Observe how the forest's training procedure changes. Without bootstrap sampling, each tree uses the full training sample, while random feature selection can still create variation between trees.

---

## 16. Important Limitations of This Teaching Dataset

This is a tiny, manually created dataset for learning Random Forest. It is not a reliable real-world student-performance predictor.

- Ten examples are far too few for reliable real-world predictions.
- The labels are supplied by us; the model learns patterns in those labels.
- The forest may overfit a small dataset.
- Feature importance does not establish causation.
- Real projects need representative data, evaluation on unseen examples, and checks for bias and data quality.

Do not use this demonstration to make real academic decisions about students.

For a real project, use a larger dataset and evaluate the model on examples that were not used for training.

---

## 17. Important Terms — Quick Revision

| Term | Simple Meaning |
|---|---|
| Random Forest | A collection of Decision Trees whose predictions are combined |
| Decision Tree | A model that predicts by asking feature-based questions |
| Feature | Input information, such as study hours |
| Label / target | Correct answer, such as PASS or FAIL |
| Bootstrap sampling | Selecting training rows with replacement |
| Random feature selection | Considering a selected subset of features at each split |
| `n_estimators` | Number of trees in the forest |
| `max_depth` | Maximum depth of each tree |
| `fit()` | Trains the forest |
| `estimators_` | Contains the fitted trees |
| `predict()` | Returns the final forest class |
| `predict_proba()` | Returns forest class probability estimates |
| Majority voting | Selecting the class with the most tree votes |
| `feature_importances_` | Impurity-based feature importance values |
| `random_state` | Controls randomness for reproducibility |

---

## 18. Complete Flow to Remember

```text
Training Examples (X) + Correct Answers (y)
                    |
                    v
          RandomForestClassifier()
                    |
                    v
                 model.fit()
                    |
                    v
          Bootstrap Training Samples
                    |
                    v
        Build Multiple Decision Trees
                    |
                    v
     Random Feature Selection at Each Split
                    |
                    v
            Trained Random Forest
                    |
                    v
          New Student Information
                    |
          +---------+----------+
          |         |          |
          v         v          v
        Tree 1    Tree 2     Tree 3 ...
          |         |          |
          v         v          v
        PASS      FAIL       PASS ...
          |         |          |
          +---------+----------+
                    |
                    v
              Majority Voting
                    |
                    v
             Final Prediction
                    |
                    v
                PASS or FAIL
```

### One-Line Teaching Summary

Random Forest builds multiple Decision Trees using bootstrap samples and random feature selection, then combines their predictions through voting to make a final classification.
