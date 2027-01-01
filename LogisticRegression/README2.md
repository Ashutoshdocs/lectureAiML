# Logistic Regression — Beginner-Friendly Teaching Guide

## What will you learn?

This guide explains Logistic Regression from the ground up and then walks through every important line and function in `03_logistic_regression.py`.

The example is deliberately simple:

> We give the computer information about a student and ask it to predict whether the student is likely to PASS or FAIL.

The three input features are:

1. Study hours per day
2. Attendance percentage
3. Previous marks

The output is:

- `0` = FAIL
- `1` = PASS

This is a **binary classification** problem because there are exactly two possible classes.

---

# Part 1 — Understand the problem before the algorithm

## 1. What is Machine Learning?

Imagine that you want to teach a child to recognize apples.

You show the child many examples:

- This is an apple.
- This is not an apple.
- This is an apple.
- This is not an apple.

After seeing enough examples, the child starts noticing patterns.

Machine Learning follows a similar idea:

1. Give the computer examples.
2. Give the correct answers for those examples.
3. Let an algorithm identify patterns.
4. Give it a new example.
5. Ask it to predict the answer.

In our student example, historical student information and their known results are the examples.

## 2. Why do we need Logistic Regression?

Suppose a school wants to estimate whether a student is likely to pass.

We have information such as study hours, attendance and previous marks. We want the computer to learn how these inputs relate to the result.

The answer is a category:

- PASS
- FAIL

Logistic Regression is commonly used for classification problems, especially when the target has two classes.

Examples of other binary classification problems:

- Email: spam or not spam
- Transaction: fraudulent or legitimate
- Customer: will renew or will not renew
- Loan application: approved or not approved

**Important:** Logistic Regression is a classification algorithm despite the word “Regression” in its name.

## 3. What are features and labels?

Consider this small dataset:

| Study hours | Attendance | Previous marks | Result |
|---:|---:|---:|---|
| 1 | 50 | 35 | 0 |
| 2 | 55 | 40 | 0 |
| 2.5 | 60 | 42 | 0 |
| 3 | 65 | 45 | 0 |
| 4 | 75 | 60 | 1 |
| 5 | 80 | 65 | 1 |
| 6 | 85 | 75 | 1 |
| 7 | 95 | 90 | 1 |

- **Features (`X`)**: The information given to the model. Here, study hours, attendance and previous marks.
- **Label (`y`)**: The answer the model must learn to predict. Here, `0` or `1`.

The model learns from pairs of information and known answers.

## 4. What does training mean?

Training means allowing the algorithm to study the examples and adjust its internal parameters so that its predictions match the known answers as closely as possible.

For Logistic Regression, those parameters include:

- **Weights**: Values that determine how strongly each feature influences the model's score.
- **Bias**: An additional value that shifts the score.

The computer learns these values during training. We do not manually choose them in the final program.

---

# Part 2 — How Logistic Regression makes a prediction

## 5. The complete idea

The model follows this conceptual flow:

```text
Student information
        |
        v
Study hours, attendance, previous marks
        |
        v
Prepare/scale the feature values
        |
        v
Calculate a weighted score using learned weights and bias
        |
        v
Apply the sigmoid function
        |
        v
Get a probability between 0 and 1
        |
        v
Use a decision threshold to choose a class
        |
        v
PASS or FAIL
```

## 6. Weights and bias

A simplified Logistic Regression score is:

`z = w1*x1 + w2*x2 + w3*x3 + b`

In this example:

- `x1` = study hours
- `x2` = attendance
- `x3` = previous marks
- `w1`, `w2`, `w3` = learned weights
- `b` = learned bias
- `z` = calculated score

Think of a weight as the influence assigned to an input.

For example, the model may learn that previous marks are useful for predicting the result. The weight represents how that feature contributes to the score, considering the other features.

A weight is not automatically a statement of cause or importance in the real world. It is a parameter used by the model.

## 7. Why do we need the sigmoid function?

The weighted score `z` can be any real number:

- It can be negative.
- It can be zero.
- It can be positive.
- It can be very large or very small.

But we want a probability between 0 and 1.

The sigmoid function converts the score into that range:

`sigmoid(z) = 1 / (1 + e^(-z))`

You do not need to memorize the formula immediately. Remember its purpose:

> Sigmoid takes a score and converts it into a probability-like value between 0 and 1.

Examples (approximately):

| Score | Sigmoid output |
|---:|---:|
| -3 | 0.047 (4.7%) |
| -1 | 0.269 (26.9%) |
| 0 | 0.500 (50%) |
| 1 | 0.731 (73.1%) |
| 3 | 0.953 (95.3%) |

A higher score gives a higher probability for the positive class.

## 8. What is a decision threshold?

A probability is not yet the final class.

A common default threshold is `0.5`:

- Probability of PASS >= 0.5 → predict PASS (`1`)
- Probability of PASS < 0.5 → predict FAIL (`0`)

The threshold can be changed depending on the problem. For example, medical screening may prefer a different threshold because missing a positive case can be costly.

`predict()` returns the class. `predict_proba()` returns the probability estimates for each class.

## 9. How does the model learn?

During training, Logistic Regression:

1. Starts with parameter values.
2. Calculates predictions for the training examples.
3. Measures how well the predictions match the known labels using a loss function.
4. Adjusts its weights and bias to reduce that loss.
5. Repeats the optimization process until it finds suitable parameter values or reaches a stopping condition.

The common loss used for binary Logistic Regression is **log loss**, also called **binary cross-entropy**.

You can understand loss as a penalty for incorrect probability predictions. Being confidently wrong receives a larger penalty than being slightly wrong.

The optimization process uses numerical methods based on gradients. You do not need to calculate derivatives by hand to use Scikit-learn.

---

# Part 3 — Understand the third Python program

The file `03_logistic_regression.py` contains the actual trained Logistic Regression model.

## 10. Install the required libraries

Run:

```bash
python -m pip install numpy scikit-learn
```

- **NumPy** helps us store and work with numerical data.
- **Scikit-learn** provides machine learning algorithms and preprocessing tools.

Run the program:

```bash
python 03_logistic_regression.py
```

## 11. Full program

```python
import numpy as np

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression

# Training inputs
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

# Correct answers: 0 = FAIL, 1 = PASS
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])

# Build the workflow
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)

# Train the model
model.fit(X, y)

print("Model training completed.")

# Get information about a new student
study_hours = float(input("Enter study hours per day: "))
attendance = float(input("Enter attendance percentage: "))
previous_marks = float(input("Enter previous marks (0-100): "))

# Put the new student's values into the expected 2D format
new_student = np.array([[study_hours, attendance, previous_marks]])

# Predict the class
predicted_class = model.predict(new_student)[0]

# Predict probabilities for both classes
probabilities = model.predict_proba(new_student)[0]

# Match each probability with its class label
class_labels = model.classes_
probability_by_class = dict(zip(class_labels, probabilities))

probability_fail = probability_by_class[0]
probability_pass = probability_by_class[1]

print("Probability of FAIL:", f"{probability_fail:.2%}")
print("Probability of PASS:", f"{probability_pass:.2%}")

if predicted_class == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")
```

---

# Part 4 — Read every import and function in simple language

## 12. `import numpy as np`

```python
import numpy as np
```

- `import` means bring a library into our program so we can use it.
- `numpy` is a library for numerical calculations and arrays.
- `as np` gives it a shorter nickname.

Instead of writing `numpy.array(...)`, we can write `np.array(...)`.

## 13. What is `np.array()`?

```python
X = np.array([
    [1, 50, 35],
    [2, 55, 40]
], dtype=float)
```

`np.array()` converts the supplied values into a NumPy array.

Each inner list represents one student:

- First value: study hours
- Second value: attendance
- Third value: previous marks

`dtype=float` tells NumPy to store the values as numbers that can include decimals.

We use a two-dimensional array because there are multiple students and multiple features.

## 14. What are `X` and `y`?

```python
X = np.array([...])
y = np.array([0, 0, 0, 0, 1, 1, 1, 1])
```

Think of a teacher giving the model questions and answer keys:

- `X` contains the student details (the questions or inputs).
- `y` contains the known results (the answer key).

There are eight rows in `X`, so there must be eight corresponding labels in `y`.

## 15. `make_pipeline()`

```python
model = make_pipeline(
    StandardScaler(),
    LogisticRegression()
)
```

A pipeline connects multiple machine learning steps in sequence.

Think of an assembly line:

1. First step prepares the data.
2. Second step trains the algorithm.

`make_pipeline()` creates the sequence and gives it a convenient name, `model`.

The order matters: StandardScaler runs before Logistic Regression.

## 16. `StandardScaler()`

```python
StandardScaler()
```

Our features have different numerical ranges:

- Study hours may be between 0 and 10.
- Attendance may be between 0 and 100.
- Previous marks may be between 0 and 100.

StandardScaler standardizes each feature using:

`scaled value = (original value - mean) / standard deviation`

In symbols:

`z = (x - μ) / σ`

- `x`: Original feature value.
- `μ`: Mean of that feature in the training data.
- `σ`: Standard deviation of that feature in the training data.

The result is that each feature is represented on a comparable scale.

Important: StandardScaler does not decide whether the student passes. It only transforms the numerical inputs.

## 17. `LogisticRegression()`

```python
LogisticRegression()
```

This creates the Logistic Regression estimator.

It is the algorithm that learns the relationship between the input features and the target labels.

At this line, the model object is created, but it has not learned from our training examples yet.

## 18. `model.fit(X, y)`

```python
model.fit(X, y)
```

This is the training step.

Read it as:

> Learn from these student details (`X`) and their correct results (`y`).

Because `model` is a pipeline, `fit()` performs the steps in order:

1. StandardScaler calculates the mean and standard deviation from `X`.
2. StandardScaler transforms the training features.
3. Logistic Regression learns its parameters using the transformed features and `y`.

After this step, the model is trained.

## 19. `input()`

```python
study_hours = input("Enter study hours per day: ")
```

`input()` pauses the program and waits for the user to type something.

By default, `input()` returns text, even if the user types a number.

## 20. `float()`

```python
study_hours = float(input("Enter study hours per day: "))
```

`float()` converts the text into a decimal number.

For example:

- User types `"5"`
- `input()` returns text `"5"`
- `float()` converts it into numeric value `5.0`

This is important because the model expects numerical inputs.

## 21. Why do we use `np.array([[...]])` for a new student?

```python
new_student = np.array([[study_hours, attendance, previous_marks]])
```

The model expects:

- Rows = number of students to predict.
- Columns = number of features per student.

Even if we predict one student, we still need a two-dimensional structure.

Correct shape:

```python
[[5, 85, 70]]
```

Not:

```python
[5, 85, 70]
```

The first format means one student with three features.

## 22. `model.predict()`

```python
predicted_class = model.predict(new_student)[0]
```

`predict()` asks the trained model to predict the class.

It returns an array because it can predict multiple rows at once.

For one student, the result may look like:

```python
[1]
```

`[0]` takes the first prediction from that array.

So `predicted_class` becomes either:

- `0` = FAIL
- `1` = PASS

## 23. `model.predict_proba()`

```python
probabilities = model.predict_proba(new_student)[0]
```

This returns the model's estimated probabilities for each class.

For example, the result might look like:

```python
[0.20, 0.80]
```

This means:

- 20% estimated probability of class 0 (FAIL).
- 80% estimated probability of class 1 (PASS).

The values are illustrative, not guaranteed output from the training data.

Why `[0]`?

Because `predict_proba()` returns one row of probabilities per input student. We are predicting one student, so `[0]` takes that student's probability row.

## 24. `model.classes_`

```python
class_labels = model.classes_
```

This tells us the order in which the model returns its class probabilities.

For our labels, it will normally be:

```python
[0, 1]
```

That means the first probability belongs to class 0 and the second belongs to class 1.

Do not assume the order without checking `classes_` when working with other label values.

## 25. `zip()` and `dict()`

```python
probability_by_class = dict(zip(class_labels, probabilities))
```

This combines each class label with its matching probability.

Imagine:

```python
class_labels = [0, 1]
probabilities = [0.20, 0.80]
```

`zip()` pairs them:

```text
(0, 0.20)
(1, 0.80)
```

`dict()` converts the pairs into a dictionary:

```python
{
    0: 0.20,
    1: 0.80
}
```

Now we can retrieve the probability by class:

```python
probability_fail = probability_by_class[0]
probability_pass = probability_by_class[1]
```

This is clearer and safer than assuming which position represents which class.

## 26. What does `:.2%` mean?

```python
print(f"Probability of PASS: {probability_pass:.2%}")
```

This is an f-string with number formatting.

- `f"..."` allows Python expressions inside `{}`.
- `:` starts the formatting instructions.
- `.2` means show two decimal places.
- `%` displays the number as a percentage.

For example:

```python
0.8
```

is displayed as:

```text
80.00%
```

## 27. `if/else`

```python
if predicted_class == 1:
    print("Prediction: PASS")
else:
    print("Prediction: FAIL")
```

This is ordinary Python conditional logic.

It checks the class predicted by the model:

- If it is 1, display PASS.
- Otherwise, display FAIL.

Notice the difference from Program 1:

- Program 1 used `if/else` to make the prediction itself.
- Program 3 uses `if/else` only to display the class that the trained model has already predicted.

---

# Part 5 — The complete program flow

## 28. Follow the program from beginning to end

```text
START
  |
  v
Import NumPy and Scikit-learn tools
  |
  v
Create X (student input examples)
  |
  v
Create y (known PASS/FAIL answers)
  |
  v
Create pipeline
  |
  +--> StandardScaler
  |
  +--> LogisticRegression
  |
  v
model.fit(X, y)
  |
  +--> Learn scaling values from training data
  |
  +--> Transform training features
  |
  +--> Learn Logistic Regression parameters
  |
  v
Ask user for a new student's information
  |
  v
Convert user input into numeric values
  |
  v
Create a 2D array for the new student
  |
  v
model.predict() ------> Predicted class
  |
  v
model.predict_proba() -> Class probabilities
  |
  v
Display PASS/FAIL and probabilities
  |
  v
END
```

## 29. What happens behind the scenes during prediction?

When you run:

```python
model.predict(new_student)
```

The pipeline automatically:

1. Takes the new student's three values.
2. Uses the mean and standard deviation learned during training.
3. Standardizes the new values.
4. Sends the standardized values to Logistic Regression.
5. Calculates a score using learned weights and bias.
6. Applies the logistic function to estimate class probabilities.
7. Applies the model's class decision rule and returns the predicted class.

You do not need to manually call StandardScaler again. The pipeline handles it.

---

# Part 6 — What should the student remember?

| Function or term | Remember it as |
|---|---|
| `np.array()` | Organize numbers into an array |
| `make_pipeline()` | Connect steps in order |
| `StandardScaler()` | Standardize feature values |
| `LogisticRegression()` | Create the classification algorithm |
| `fit(X, y)` | Train using examples and answers |
| `input()` | Ask the user for information |
| `float()` | Convert text to a number |
| `predict()` | Predict the class |
| `predict_proba()` | Get probability estimates |
| `classes_` | Check the class order |
| `zip()` | Pair class labels and probabilities |
| `dict()` | Store pairs as key-value mappings |
| `if/else` | Display a message based on the prediction |

## 30. Questions the student should be able to answer

1. Why is this a classification problem?
2. What is the difference between `X` and `y`?
3. What does training mean?
4. Why do we need weights and bias?
5. Why do we use sigmoid?
6. What does StandardScaler do?
7. Why is StandardScaler placed before LogisticRegression?
8. What happens when we call `fit()`?
9. What is the difference between `predict()` and `predict_proba()`?
10. Why do we use a two-dimensional array for one new student?

If the student can explain these questions in their own words, they have understood the core workflow.

---

# Important limitations of this demonstration

This project uses only eight training examples to keep the code easy to read. It is a teaching dataset, not a reliable model for real student decisions.

The example also uses a very small dataset without a separate test set. In a real project:

1. Collect more representative data.
2. Check data quality and missing values.
3. Split data into training and test sets.
4. Fit the complete pipeline only on training data.
5. Evaluate on unseen test data.
6. Check class balance, precision, recall and other suitable metrics.
7. Review whether the features and predictions are fair and appropriate.

A predicted probability is an estimate from the model, not a guarantee that a student will pass.

**Final takeaway:** Logistic Regression learns a mathematical relationship between input features and known class labels. It converts its calculated score into class probabilities and uses a decision rule to predict a class.
