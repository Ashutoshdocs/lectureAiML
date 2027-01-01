# Decision Tree Classifier — Beginner-Friendly Full Project

## Project goal

Learn Decision Tree Classification using one simple question:

> Can we predict whether a student will PASS or FAIL using study hours, attendance and previous marks?

This project has three programs. Each one advances the previous program.

| File | Approach | Main lesson |
|---|---|---|
| `01_condition_based.py` | if/elif rules | A programmer writes the decision rules |
| `02_manual_decision_tree.py` | Manually written question branches | A tree asks questions and follows branches |
| `03_sklearn_decision_tree.py` | Scikit-learn classifier | The algorithm learns questions and split points from examples |

The dataset is intentionally tiny and invented for teaching. It is not suitable for real student decisions.

---

# Part 1 — Understand the problem

## 1. What is classification?

Classification means predicting a category.

Examples:
- Email: spam or not spam
- Transaction: fraudulent or legitimate
- Student: PASS or FAIL

Our target has two classes:
- `0` = FAIL
- `1` = PASS

So this is binary classification.

## 2. What is a Decision Tree?

A Decision Tree is a supervised machine learning algorithm that makes a prediction by asking a sequence of questions about the input.

Think of a flowchart:
1. Ask a question.
2. Follow the YES or NO branch.
3. Ask another question if needed.
4. Stop at a final answer.

For our student example, questions might be:
- Is attendance below 60%?
- Are study hours below 3?
- Are previous marks below 45?

The trained algorithm chooses useful questions and thresholds from data.

## 3. Tree vocabulary

| Term | Layman meaning |
|---|---|
| Root node | First question at the top |
| Decision node | A question that splits examples |
| Branch | Path taken after an answer |
| Leaf node | Final answer; no more questions |
| Split | Dividing examples into groups |
| Feature | Input column used for a question |
| Threshold | Boundary in a question, e.g. attendance <= 60 |
| Depth | Number of decision levels along a path |
| Parent node | Node that splits into child nodes |
| Child node | Node created by a parent split |

Example tree:

```text
                 Attendance < 60?
                  /            \\
                YES             NO
                 |               |
               FAIL        Study hours < 3?
                             /          \\
                           YES           NO
                            |             |
                          FAIL      Previous marks < 45?
                                      /          \\
                                    YES           NO
                                     |             |
                                   FAIL          PASS
```

---

# Part 2 — Program 1: Condition-based programming

File: `01_condition_based.py`

We write the rules ourselves:

```python
if attendance < 60:
    prediction = "FAIL"
elif study_hours < 3:
    prediction = "FAIL"
elif previous_marks < 45:
    prediction = "FAIL"
else:
    prediction = "PASS"
```

Read in plain English:
1. If attendance is below 60, predict FAIL.
2. Otherwise, check study hours.
3. If study hours are below 3, predict FAIL.
4. Otherwise, check previous marks.
5. If previous marks are below 45, predict FAIL.
6. If none of the conditions is true, predict PASS.

Ask: **Who selected these thresholds?**

Answer: The programmer. The computer did not learn them from examples.

---

# Part 3 — Program 2: Manually build a decision tree

File: `02_manual_decision_tree.py`

This program uses the same questions, but makes the tree's branching structure explicit.

For example, a run might show:

```text
Attendance < 60? NO
Study hours < 3? NO
Previous marks < 45? YES
Leaf reached: FAIL
```

This is a tree-shaped program, but it is still manually designed. We chose all questions and thresholds.

---

# Part 4 — Program 3: Actual Decision Tree Classifier

File: `03_sklearn_decision_tree.py`

Now the algorithm learns the questions and split thresholds from the labelled examples.

## 4. Install and run

```bash
python -m pip install numpy scikit-learn matplotlib
python 03_sklearn_decision_tree.py
```

- NumPy stores numerical data.
- Scikit-learn provides the Decision Tree algorithm.
- Matplotlib draws the tree.

## 5. Understand the training data

`X` contains the input features:
- Study hours
- Attendance
- Previous marks

`y` contains the known answer:
- 0 = FAIL
- 1 = PASS

Each row in X must have one matching label in y.

## 6. What happens when the model trains?

```python
model = DecisionTreeClassifier(
    criterion="gini",
    max_depth=3,
    random_state=42
)

model.fit(X, y)
```

The classifier considers possible questions and thresholds. It evaluates how well each split separates the classes, chooses a useful split, and repeats on the child groups until a stopping condition is met.

### `criterion="gini"`

Gini impurity measures how mixed the classes are in a group.

For two classes:

`Gini = 1 - (p_FAIL^2 + p_PASS^2)`

- A group containing only PASS has Gini 0.
- A group containing only FAIL has Gini 0.
- A group containing a mix of PASS and FAIL has a higher value.

The tree prefers splits that reduce the weighted impurity of the child groups.

### `max_depth=3`

Limits the maximum number of decision levels.

A very deep tree can memorize training examples and fail to generalize. This is called overfitting. Limiting depth is one way to control tree complexity.

### `random_state=42`

Makes random choices reproducible where applicable. `42` is simply a chosen seed; it has no special ML meaning.

## 7. Explain every import and function

### `import numpy as np`

Imports NumPy for numerical arrays. `np` is a short nickname.

### `np.array()`

```python
X = np.array([...], dtype=float)
```

Converts the values into an array. Each inner list is one student. `dtype=float` allows decimal values.

### `DecisionTreeClassifier()`

Creates the classification algorithm. It learns decision questions and split thresholds from labelled examples.

### `model.fit(X, y)`

Trains the tree using the input examples and their correct labels. This is where the algorithm learns the tree structure.

### `export_text()`

```python
print(export_text(model, feature_names=feature_names))
```

Prints the learned questions and branches as readable text. The exact thresholds depend on the training data and settings.

### `input()`

Asks the user to type information. Python initially receives the answer as text.

### `float()`

Converts the typed text into a number. For example, `"4.5"` becomes `4.5`.

### `np.array([[...]])`

Creates a two-dimensional array for one new student. Rows are students and columns are features. The double brackets are required because the model expects a collection of samples.

### `model.predict()`

```python
prediction = model.predict(new_student)[0]
```

The new student starts at the root, follows the learned conditions and reaches a leaf. The leaf provides the predicted class. `[0]` takes the first prediction from the returned array.

### `model.predict_proba()`

Returns estimated class proportions at the leaf reached by the new example. The order follows `model.classes_`. These estimates are not necessarily calibrated real-world probabilities.

### `zip()`

Pairs each class label with its matching probability so they can be displayed together.

### `model.apply()`

Returns the leaf-node ID reached by each input row. It helps us inspect the student's route through the tree.

### `plt.figure()`

Creates the drawing area. `figsize` controls its dimensions.

### `plot_tree()`

Draws the trained tree:
- `feature_names`: names of input columns
- `class_names`: readable class labels
- `filled=True`: colour the nodes by class information
- `rounded=True`: use rounded node boxes

### `plt.tight_layout()`

Adjusts spacing so labels and nodes fit better.

### `plt.savefig()`

Saves the drawing to `decision_tree.png` in the current working directory. `dpi` controls image resolution.

---

# Part 5 — How does the tree learn?

1. Put all training examples at the root.
2. Consider possible features and split thresholds.
3. Measure class impurity before and after a split.
4. Choose a split that reduces weighted impurity.
5. Repeat the process on child nodes.
6. Stop when a stopping condition is reached.

This repeated process is called recursive splitting.

## Gini example

Suppose a group has 4 PASS and 4 FAIL:

- `p_PASS = 4/8 = 0.5`
- `p_FAIL = 4/8 = 0.5`

`Gini = 1 - (0.5^2 + 0.5^2) = 0.5`

If a group has 8 PASS and 0 FAIL:

`Gini = 1 - (1^2 + 0^2) = 0`

That group is pure.

The algorithm seeks splits that create child groups with lower weighted impurity.

## What is overfitting?

A very deep tree may memorize the training examples rather than learn patterns that work on new examples.

Ways to control complexity include:
- `max_depth`
- `min_samples_split`
- `min_samples_leaf`
- `ccp_alpha` for cost-complexity pruning

---

# Part 6 — Complete program flow

```text
START
  |
  v
Import NumPy, Decision Tree and plotting tools
  |
  v
Create X: student features
  |
  v
Create y: known PASS/FAIL labels
  |
  v
Create DecisionTreeClassifier
  |
  v
model.fit(X, y)
  |
  +--> Consider possible feature splits
  |
  +--> Measure impurity
  |
  +--> Choose a useful split
  |
  +--> Repeat to grow the tree
  |
  v
Trained decision tree
  |
  v
export_text() displays learned questions
  |
  v
Ask user for new student details
  |
  v
model.predict()
  |
  +--> Start at root
  +--> Follow learned conditions
  +--> Reach a leaf
  |
  v
Return PASS or FAIL
  |
  v
predict_proba() returns leaf class proportions
  |
  v
plot_tree() draws and saves the tree
  |
  v
END
```

---

# Part 7 — Compare all three programs

| Concept | Program 1 | Program 2 | Program 3 |
|---|---|---|---|
| Rules | Written manually | Questions written manually | Learned from data |
| Tree structure | if/elif | Explicit branches | Trained tree |
| Learns from examples | No | No | Yes |
| Finds split thresholds | No | No | Yes |
| Uses Gini | No | No | Yes |

Ask the learner:

**Program 2 already looks like a Decision Tree. Why do we need Program 3?**

Answer: Program 2 uses questions and thresholds we selected. Program 3 examines labelled examples and learns useful questions and thresholds according to its splitting criterion.

---

# Part 8 — Practice activities

## Activity 1: Change tree depth

Try `max_depth=1`, then `max_depth=5`.

Ask:
- Does the tree become smaller or larger?
- Does it ask more questions?
- Can a deeper tree overfit?

## Activity 2: Change the criterion

Try:

```python
criterion="entropy"
```

Entropy is another measure of class uncertainty. A tree using entropy selects splits based on information gain.

## Activity 3: Add a student

Add one new row to X and its matching label to y. Ask whether the learned tree changes.

## Activity 4: Follow a prediction path

Give the learner new student values. Ask them to follow the learned conditions from the root to a leaf.

---

# What the learner should remember

| Term | Simple meaning |
|---|---|
| Decision Tree | Model that predicts by asking questions |
| Root | First question |
| Branch | Path after an answer |
| Leaf | Final prediction |
| Split | Divide examples into groups |
| Threshold | Boundary in a question |
| Gini | Measures class mixture |
| Entropy | Another measure of uncertainty |
| Information gain | Reduction in uncertainty after a split |
| Depth | Number of decision levels |
| Overfitting | Memorizing training examples too closely |
| `fit()` | Learn the tree from examples |
| `predict()` | Follow the tree to predict a class |
| `predict_proba()` | Estimate class proportions at a leaf |
| `export_text()` | Show learned questions as text |
| `plot_tree()` | Draw the learned tree |

## Final explanation

"A Decision Tree is a supervised machine learning algorithm. It learns questions from labelled examples. Each question divides the data into smaller groups. The algorithm continues splitting until a stopping condition is reached. When a new example arrives, it follows the learned questions from the root to a leaf, and the leaf provides the prediction."

## Important limitations

This project uses only ten invented examples. It is for teaching, not real student-performance decisions.

A real project should:
1. Collect representative, appropriate data.
2. Split into training and test sets.
3. Fit the tree only on training data.
4. Evaluate on unseen test data.
5. Tune depth and other parameters using validation or cross-validation.
6. Check class balance and metrics such as precision, recall and F1-score.
7. Check for data leakage and unfair or inappropriate features.

The class proportions at a leaf are estimates, not guaranteed calibrated probabilities.

**Final takeaway:** A Decision Tree learns a sequence of questions from data. It predicts by following branches from the root node to a leaf node.
