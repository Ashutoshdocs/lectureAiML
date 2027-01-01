# Random Forest Classifier — Three-Level Learning Project

This beginner-friendly project teaches **why Random Forest is useful, how it works, and how it learns**. The same small student PASS/FAIL problem is used in all three programs.

Inputs:
- Study hours per day
- Attendance percentage
- Previous exam marks

There are only **10 training examples**. This is deliberately small for classroom inspection. It is not enough to build a reliable real-world student prediction system.

## 1. Purpose: why do we need Random Forest?

A Decision Tree predicts by asking questions and following branches. For example:
- Is study time at least three hours?
- Is attendance above a threshold?
- Are previous marks high enough?

A single tree is easy to explain, but it can overfit: it may learn details specific to its training examples and become sensitive to small data changes.

Random Forest combines multiple decision trees. Imagine asking several teachers for an opinion:
- Each tree predicts PASS or FAIL.
- The trees cast votes.
- The class with the most votes becomes the forest prediction.

A real Random Forest creates diversity between its trees using two important ideas:

1. **Bootstrap sampling:** each tree receives a random sample of training rows, selected *with replacement*. A row can appear more than once in a tree's sample, while another row may be left out.
2. **Random feature selection:** at each split, a tree considers a randomly selected subset of features rather than always considering every feature.

The different trees are therefore not simply identical copies. Combining their predictions often makes the result more stable than relying on one tree.

## 2. What type of problem is this?

This is **classification** because the output is a category:
- `0` = FAIL
- `1` = PASS

The inputs are called **features**. The expected answer is called the **label** or **target**.

In the code:
- `X` is the feature matrix. Each row represents one student.
- `y` is the label array. Each label belongs to the row at the same index in `X`.
- `fit()` trains a model.
- `predict()` predicts a class for new input.

## 3. Project files

```text
random_forest_classifier_learning_project/
|
|-- 01_condition_based.py
|-- 02_manual_random_forest.py
|-- 03_sklearn_random_forest.py
|-- README.md
```

## LEVEL 1 — Human-written conditions

File: `01_condition_based.py`

Run:

```bash
python 01_condition_based.py
```

The program asks the user for three values. `input()` reads text from the keyboard; `float()` converts it to a number.

Example:

```python
if hours >= 3 and attendance >= 75 and marks >= 40:
    result = "PASS"
```

In plain English: if the student studies at least three hours, has attendance of at least 75%, and previous marks of at least 40, return PASS.

This is **not Machine Learning**. A human wrote the conditions. The computer only follows them.

## LEVEL 2 — Manually combine tree decisions

File: `02_manual_random_forest.py`

Run:

```bash
python 02_manual_random_forest.py
```

This program contains three functions: `tree_1()`, `tree_2()`, and `tree_3()`. Each function receives the same student features and returns PASS or FAIL using its own manually written decision rules.

### Understand the important code

```python
votes = [
    tree_1(hours, attendance, marks),
    tree_2(hours, attendance, marks),
    tree_3(hours, attendance, marks),
]
```

This calls all three functions and stores their results in a Python list. A possible list is `["PASS", "FAIL", "PASS"]`.

```python
pass_votes = votes.count("PASS")
fail_votes = votes.count("FAIL")
```

`list.count()` counts how often a value appears. Here, PASS has two votes and FAIL has one. The majority class wins.

`enumerate(votes, start=1)` lets us print Tree 1, Tree 2, and Tree 3 rather than starting the numbering at zero.

### Important limitation

Level 2 is a **manual voting simulation**, not a complete Random Forest implementation. We wrote the tree rules ourselves. This program does not:
- create bootstrap samples;
- randomly select features at split time;
- train decision trees from labelled examples;
- search for useful split points.

Its purpose is to teach the central idea of combining multiple tree predictions.

## LEVEL 3 — Actual Random Forest using Scikit-learn

File: `03_sklearn_random_forest.py`

Install:

```bash
python -m pip install numpy scikit-learn
```

Run:

```bash
python 03_sklearn_random_forest.py
```

### Step 1 — Imports

```python
import numpy as np
from sklearn.ensemble import RandomForestClassifier
```

- `numpy` helps store numerical data in arrays.
- `RandomForestClassifier` is Scikit-learn's implementation for predicting categories.
- `ensemble` contains algorithms that combine multiple models.

### Step 2 — Features and labels

```python
X = np.array([
    [1, 45, 25],
    ...
])
```

Every row follows the order `[study_hours, attendance, previous_marks]`. For example, `[4, 80, 52]` represents a student who studies four hours, has 80% attendance, and scored 52 previously.

`np.array()` converts the Python list into a NumPy array. Scikit-learn expects a feature matrix with rows and columns.

```python
y = np.array([0, 0, 0, 1, 1, 1, 1, 0, 1, 1])
```

Each value is the known result for the matching row of `X`. The algorithm learns from these examples and labels.

### Step 3 — Create the model

```python
model = RandomForestClassifier(
    n_estimators=5,
    max_depth=3,
    random_state=42,
    bootstrap=True
)
```

| Setting | Meaning |
|---|---|
| `n_estimators=5` | Build five decision trees. |
| `max_depth=3` | Limit how deep each tree can grow. |
| `random_state=42` | Fix the random seed so this demo is repeatable. |
| `bootstrap=True` | Train each tree using a bootstrap sample of training rows. |

**Bootstrap example:** if the original rows are `A B C D E`, one sample might be `A C C D E`. Sampling is with replacement, so `C` can appear twice. This is an illustration, not the exact sample produced by this run.

For classification, Scikit-learn's default `max_features="sqrt"` means that a random subset of features is considered at each split. We leave this default unchanged.

### Step 4 — Train the forest

```python
model.fit(X, y)
```

`fit()` means learn from the examples. At a high level, the algorithm:
1. Builds the requested number of trees.
2. Creates a bootstrap sample for each tree.
3. Grows each tree by selecting useful feature splits, considering a random subset of features at each split.
4. Respects limits such as `max_depth`.

The result is a fitted forest. We did not manually write the decision rules for these trees; the algorithm finds splits from the training examples.

### Step 5 — Get input from the user

```python
hours = float(input(...))
attendance = float(input(...))
marks = float(input(...))
```

`input()` reads the typed value. `float()` converts it to a number so it can be used as a numerical feature.

### Step 6 — Make a 2D input array

```python
new_student = np.array([[hours, attendance, marks]])
```

Why two pairs of square brackets? Scikit-learn expects a two-dimensional matrix: `[number of rows, number of feature columns]`. We have one student (one row) and three features (three columns).

### Step 7 — Predict

```python
prediction = int(model.predict(new_student)[0])
```

`predict()` asks the complete forest to classify the new student. It returns an array of predictions; `[0]` extracts the prediction for the first (and only) student.

The forest combines the individual trees' votes and chooses the majority class.

### Step 8 — Inspect individual tree votes

```python
for number, tree in enumerate(model.estimators_, start=1):
    vote = int(tree.predict(new_student)[0])
```

`model.estimators_` contains the individual decision trees built during training. The loop asks each tree for its own prediction. `enumerate()` supplies a readable tree number.

This is useful for teaching: students can see that the final answer comes from multiple trees.

### Step 9 — Probability estimates

```python
probabilities = model.predict_proba(new_student)[0]
```

`predict_proba()` returns estimated class probabilities based on the fraction of tree votes for each class. With five trees, a vote proportion can move in steps of 20 percentage points.

For example, three PASS votes and two FAIL votes correspond to 60% and 40% vote proportions. These are model estimates, not a guarantee that the real-world outcome has exactly that probability.

`zip(model.classes_, probabilities)` pairs each class identifier with its probability so both can be printed together.

### Step 10 — Feature importance

```python
model.feature_importances_
```

This gives a model-derived summary of how much each feature contributed to impurity reduction across the fitted trees. It can be used as a teaching aid to inspect which features were useful to the model.

It does **not** prove that a feature causes a student to pass. It is not a fairness measure, and it can be misleading when features are correlated or the dataset is tiny.

## 4. What is Gini impurity?

A decision tree needs a way to judge whether a split makes groups more organised. One common measure is Gini impurity:

\[
Gini = 1 - \sum_{i=1}^{k} p_i^2
\]

Here, each \(p_i\) is the proportion of one class in the node.

For a node containing four PASS and four FAIL examples:

\[
Gini = 1 - (0.5^2 + 0.5^2) = 0.5
\]

If all eight examples are PASS:

\[
Gini = 1 - (1^2 + 0^2) = 0
\]

A Gini value of zero means the node is pure. A tree evaluates candidate splits and prefers splits that reduce impurity. Random Forest builds multiple trees using the decision-tree splitting process, along with random sampling and feature selection.

## 5. Complete program flow

```text
Start
  |
  v
Import NumPy and RandomForestClassifier
  |
  v
Prepare X (features) and y (labels)
  |
  v
Create RandomForestClassifier
  |
  v
model.fit(X, y)
  |
  +--> Bootstrap sample --> Train Tree 1
  +--> Bootstrap sample --> Train Tree 2
  +--> Bootstrap sample --> Train Tree 3
  +--> ... remaining trees
  |
  v
Forest is trained
  |
  v
Ask user for a new student's values
  |
  v
Convert values into a 2D NumPy array
  |
  v
Each tree predicts PASS or FAIL
  |
  v
Combine votes; majority class wins
  |
  v
Display prediction, votes, probability estimates
  |
  v
End
```

## 6. Compare the three levels

| Level | What happens? | Does it learn? |
|---|---|---|
| 1 — Conditions | Human writes `if/else` rules | No |
| 2 — Manual forest | Human writes several tree-like rules and combines votes | No |
| 3 — Scikit-learn | Algorithm trains multiple trees from labelled examples | Yes |

The key transition is Level 2 to Level 3: we stop writing the trees' rules and let the algorithm discover useful splits from data.

## 7. How does Random Forest handle noise?

Noise is imperfect or misleading information. Examples:
- A student who studies a lot may still fail due to illness.
- Attendance may contain an incorrect entry.
- Previous marks may not represent current preparation.

A single tree can react strongly to unusual training examples. Random Forest can reduce some sensitivity because different trees see different bootstrap samples and consider different feature subsets. Voting across trees can make the result more stable.

But Random Forest does not automatically clean bad data or guarantee that noise will not affect predictions. Incorrect labels and biased training data can still lead to poor or unfair predictions.

## 8. Classroom experiments

Try one change at a time:

1. Change `n_estimators=5` to `n_estimators=20`. What happens to the number of votes?
2. Change `max_depth=3` to `max_depth=1`. How does restricting tree depth affect predictions?
3. Try `max_depth=None`. Discuss why very deep trees may overfit.
4. Change `random_state=42` to another integer and compare the predictions.
5. Change one label in `y` and retrain. Does the learned forest change?
6. Compare the forest's prediction with each individual tree's vote.

## 9. Important terms

| Term | Simple meaning |
|---|---|
| Decision Tree | A model that asks questions and follows branches |
| Random Forest | Multiple decision trees combined into one model |
| Ensemble | A group of models working together |
| Estimator | One model in the ensemble; here, one decision tree |
| `n_estimators` | Number of trees |
| Bootstrap | Random sampling with replacement |
| Feature subset | Random subset of input features considered at a split |
| Voting | Combining tree predictions to choose a class |
| `fit()` | Train the model |
| `predict()` | Predict a class |
| `predict_proba()` | Return estimated class probabilities |
| `max_depth` | Maximum allowed depth of a tree |
| `random_state` | Seed used to make random behaviour repeatable |

## 10. Limitations and responsible use

- Ten examples are for learning the mechanics, not for reliable predictions.
- The dataset is illustrative and does not represent real student outcomes.
- A model can learn bias from its training data.
- Feature importance does not prove cause and effect.
- Probability estimates are not guarantees.
- A real project needs separate test data, suitable evaluation metrics, and fairness checks.

Do not use this toy program to make real academic decisions about students.

## 11. Final teaching summary

1. Level 1: we write rules and the computer follows them.
2. Level 2: we write three small decision-tree-like functions and combine their votes.
3. Level 3: we provide examples and labels; Scikit-learn learns multiple trees and combines their predictions.
4. Random Forest uses bootstrap samples and random feature selection to create diverse trees.
5. For classification, the trees vote and the majority class becomes the forest prediction.
