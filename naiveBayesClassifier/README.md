# Naive Bayes Classifier — Three-Level Learning Project

A beginner-friendly, practical project to understand **why Naive Bayes is used, how probability helps classification, and how a model learns from examples**.

We use one familiar problem throughout: classify a short email message as **SPAM** or **NOT SPAM**.

The example dataset contains only 10 short messages so students can read and understand every training example. This is a teaching dataset, not a production spam filter.

---

## 1. Purpose: why do we need Naive Bayes?

Imagine an email inbox receiving many messages. We want to identify which messages may be spam.

A manually written program could search for words such as "win money" or "claim prize". But real messages use many different words and combinations. Writing every possible rule manually becomes difficult.

Machine Learning lets us provide example messages with known labels:
- SPAM
- NOT SPAM

The algorithm learns patterns from the examples and predicts the class of a new message.

Naive Bayes is a probability-based classification algorithm. It uses Bayes' theorem and a simplifying assumption about features.

## 2. What is Bayes' theorem?

Bayes' theorem explains how to update a probability when we observe evidence.

For spam detection:
- A = the message is SPAM.
- B = we observe particular words in the message.
- P(A) = prior probability of spam before considering the observed words.
- P(B|A) = likelihood of seeing those words if the message is spam.
- P(A|B) = probability of spam after considering the words.

<LearningViz type_id="BAYES_THEOREM" initial_values={{"pA":0.5,"pBGivenA":0.8,"pBGivenNotA":0.2}}/>

In simple language:

> Start with how common spam is. Then consider how likely the observed words are in spam. Update the probability and compare it with the other class.

The denominator P(B) ensures the result is a valid probability. For comparing classes, we can compare the unnormalised scores and select the larger one.

## 3. Why is it called "Naive" Bayes?

A message can contain many words. Naive Bayes makes a simplifying assumption:

**Given the class, it treats the features as conditionally independent of one another.**

For example, when estimating whether a message is spam, it treats the evidence from "free", "prize", and "claim" as if each word contributes independently once the class is known.

Real language does not work exactly this way. Words influence one another and context matters. The assumption is called "naive", but the method can still work surprisingly well for many text classification tasks.

## 4. Project structure

```text
naive_bayes_classifier_learning_project/
|
|-- 01_condition_based.py
|-- 02_manual_naive_bayes.py
|-- 03_sklearn_naive_bayes.py
|-- README.md
```

The same spam-detection problem is taught at three levels.

---

# LEVEL 1 — Human-written keyword conditions

File: `01_condition_based.py`

Run:

```bash
python 01_condition_based.py
```

The program asks the user to enter an email message.

```python
message = input("Enter a short email message: ").lower()
```

- `input()` reads the message typed by the user.
- `.lower()` converts the text to lowercase, so `FREE` and `free` are treated the same by these rules.

```python
if "win money" in message or "claim prize" in message or "free gift" in message:
    result = "SPAM"
```

`in` checks whether a phrase exists in the message. `or` means that any one matching phrase is enough.

### Does Level 1 use Machine Learning?

No. A human has written the keyword rules. The computer only checks them.

Teaching point: this is the simple starting point that we will improve in the next levels.

---

# LEVEL 2 — Manually calculate Naive Bayes

File: `02_manual_naive_bayes.py`

Run:

```bash
python 02_manual_naive_bayes.py
```

This program counts words in a tiny labelled dataset and calculates class scores using a simplified Bernoulli Naive Bayes approach.

It is intentionally more mathematical so students can see what probability calculations are happening.

## Step 1 — Training examples

```python
training_data = [
    ("win money now", "SPAM"),
    ("claim free prize", "SPAM"),
    ...
]
```

Each tuple contains:
- the email message;
- its known class label.

The algorithm uses these labelled examples to calculate statistics.

## Step 2 — Vocabulary

```python
vocabulary = ["win", "money", "claim", ...]
```

The vocabulary is the list of words considered by this teaching example.

We keep it fixed and small so students can inspect the calculations. Real text vectorizers build a vocabulary from the training messages.

## Step 3 — Tokenize

```python
def tokenize(text):
    return set(text.lower().split())
```

- `lower()` makes text lowercase.
- `split()` separates a sentence into words.
- `set()` stores unique words, so repeated occurrences of a word count only once in this Bernoulli example.

For example:

```text
"Free gift free"
```

becomes:

```text
{"free", "gift"}
```

## Step 4 — Count documents and word presence

```python
def train_counts(data, words):
```

This function creates:
- a count of how many messages belong to each class;
- a count of how many messages in each class contain each vocabulary word.

It loops through the labelled training messages and checks whether each vocabulary word is present.

This is the learning/statistics preparation step in our manual implementation.

## Step 5 — Prior probability

```python
prior = class_docs[label] / total_docs
```

Prior means the probability of a class before looking at the new message.

Our dataset contains:
- 3 SPAM messages out of 6.
- 3 NOT_SPAM messages out of 6.

So each class prior is 3/6 = 0.5.

In a different dataset, the class proportions may not be equal.

## Step 6 — Likelihood of a word

For this manual program we use **Bernoulli Naive Bayes**, which considers whether each vocabulary word is present or absent.

With Laplace smoothing:

\[
P(word\ present \mid class) =
\frac{count + 1}{documents\ in\ class + 2}
\]

Why add 1 and 2?
- Add 1 to the word count.
- Add 2 to the denominator because there are two possible outcomes: present or absent.

This prevents a word probability from becoming exactly zero or one just because the tiny training dataset did not contain an observation.

For each vocabulary word:
- If the word is present in the new message, add the log of its presence probability.
- If it is absent, add the log of its absence probability.

## Step 7 — Why use logarithms?

Naive Bayes multiplies many probabilities. Multiplying many small decimal values can produce extremely tiny numbers.

Instead of multiplying probabilities directly, we add their logarithms:

\[
\log(a \times b) = \log(a) + \log(b)
\]

The larger log score represents the more likely class under this model.

The program compares the SPAM and NOT_SPAM scores and chooses the larger one.

### Important limitation of Level 2

This is a small manual teaching implementation using:
- a fixed vocabulary;
- binary word presence/absence;
- Bernoulli-style likelihoods;
- Laplace smoothing;
- log scores.

It is not intended to reproduce every detail of Scikit-learn's default text classifier. It makes the probability calculations visible.

---

# LEVEL 3 — Actual Naive Bayes using Scikit-learn

File: `03_sklearn_naive_bayes.py`

Install:

```bash
python -m pip install scikit-learn
```

Run:

```bash
python 03_sklearn_naive_bayes.py
```

This program uses:
- `CountVectorizer` to convert words into numbers;
- `MultinomialNB` to learn a Naive Bayes text classifier;
- a pipeline to connect these steps.

## Step 1 — Imports

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
```

- `CountVectorizer` converts text into a numerical word-count representation.
- `MultinomialNB` is the Multinomial Naive Bayes classifier, commonly used for word-count features.
- `make_pipeline` connects preprocessing and the model.

## Step 2 — Training messages

```python
messages = [
    "win money now",
    ...
]
```

Each string is one email example.

## Step 3 — Labels

```python
labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
```

- `1` = SPAM
- `0` = NOT SPAM

Each label corresponds to the message at the same position.

## Step 4 — Create the pipeline

```python
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB(alpha=1.0)
)
```

The pipeline runs steps in order.

### What does CountVectorizer do?

A computer cannot directly perform probability calculations on raw sentences. CountVectorizer creates a vocabulary and converts each message into counts of those words.

Example vocabulary:

```text
["free", "gift", "meeting", "money", "project"]
```

Example message:

```text
"free gift free"
```

Its count representation is:

```text
[2, 1, 0, 0, 0]
```

Each number represents how many times the corresponding vocabulary word appears.

This numerical representation is often called a document-term matrix.

### What does MultinomialNB do?

`MultinomialNB` learns:
- how common each class is;
- how frequently each word appears in each class;
- smoothed probability estimates used for classification.

`alpha=1.0` applies Laplace/additive smoothing. It helps prevent unseen words from receiving zero likelihood in the model's probability calculations.

MultinomialNB uses word counts, unlike the manual Bernoulli-style Level 2 example, which uses word presence/absence.

## Step 5 — Train

```python
model.fit(messages, labels)
```

`fit()` trains the pipeline:
1. CountVectorizer learns the vocabulary from the training messages.
2. It converts each message into word-count features.
3. MultinomialNB learns class and word statistics from those features and labels.

This is where the model learns from examples.

## Step 6 — User input

```python
new_message = input("Enter an email message to check: ")
```

The user supplies a new email message that was not part of the training examples.

## Step 7 — Predict

```python
prediction = int(model.predict([new_message])[0])
```

- `[new_message]` supplies a list containing one message.
- `predict()` returns the predicted class.
- `[0]` extracts the first prediction.

The pipeline automatically applies the same vectorization process used during training.

## Step 8 — Probability estimates

```python
probabilities = model.predict_proba([new_message])[0]
```

This returns estimated probabilities for each class.

For example, the output might show:
- SPAM: 85%
- NOT SPAM: 15%

These are model estimates based on the learned statistics, not guarantees that the message truly belongs to that class.

## Step 9 — Inspect the learned vocabulary

```python
vectorizer = model.named_steps["countvectorizer"]
classifier = model.named_steps["multinomialnb"]
```

`named_steps` accesses individual components inside the pipeline.

```python
vectorizer.get_feature_names_out()
```

Displays the vocabulary learned from the training messages.

```python
classifier.classes_
```

Displays the class labels in the order used by the classifier's probability output.

---

## 5. Complete program flow

```text
Start
  |
  v
Import Scikit-learn components
  |
  v
Prepare training messages and labels
  |
  v
Create Pipeline
  |
  +--> CountVectorizer
  |
  +--> MultinomialNB
  |
  v
Call model.fit(messages, labels)
  |
  +--> Build vocabulary
  |
  +--> Convert messages into word counts
  |
  +--> Learn class and word probabilities
  |
  v
Trained model
  |
  v
Ask user for a new email
  |
  v
Convert email into word-count features
  |
  v
Calculate class scores/probabilities
  |
  v
Choose SPAM or NOT SPAM
  |
  v
Display prediction
  |
  v
End
```

---

## 6. Bernoulli vs Multinomial Naive Bayes

| Type | What it considers | Typical use |
|---|---|---|
| BernoulliNB | Whether a feature is present or absent | Binary word-presence features |
| MultinomialNB | How many times a feature occurs | Word-count text features |
| GaussianNB | Continuous features modelled with Gaussian distributions | Numerical measurements |

Our Level 2 manual program demonstrates Bernoulli-style word presence. Level 3 uses MultinomialNB with word counts. Both are Naive Bayes variants, but their feature assumptions differ.

---

## 7. How does Naive Bayes handle noise?

Noise can include:
- spelling mistakes;
- irrelevant words;
- unusual email wording;
- incorrect training labels.

Naive Bayes can still work well for text because it learns statistical word patterns instead of requiring exact phrases. Smoothing helps with words that were not observed in a particular class during training.

However:
- A very small dataset can produce unreliable estimates.
- Incorrect labels can teach the model incorrect patterns.
- Unseen or misspelled words may provide little useful evidence.
- The independence assumption is not fully true for natural language.

Naive Bayes does not automatically clean text or guarantee correct predictions.

---

## 8. Classroom experiments

1. Enter `Congratulations you won a free gift`.
2. Enter `Please review the project meeting notes`.
3. Enter `claim your prize now`.
4. Try a message containing both spam-like and normal words.
5. Add another SPAM message to `messages` and add a matching `1` to `labels`.
6. Add a NOT SPAM example and matching `0`.
7. Change `alpha=1.0` to `alpha=0.1` or `alpha=2.0` and compare the results.
8. Compare the manual Bernoulli approach in Level 2 with MultinomialNB in Level 3.

When adding a training message, always add its correct label at the same index.

---

## 9. Important terms

| Term | Simple meaning |
|---|---|
| Bayes' theorem | Updates probability using observed evidence |
| Prior | Class probability before considering the new evidence |
| Likelihood | How likely the evidence is for a particular class |
| Posterior | Updated probability after considering evidence |
| Naive assumption | Features are treated as conditionally independent given the class |
| Vocabulary | Words/features known to the text vectorizer |
| Tokenize | Split text into smaller units such as words |
| CountVectorizer | Converts text into word-count numbers |
| MultinomialNB | Naive Bayes model for count-like features |
| BernoulliNB | Naive Bayes model for binary presence/absence features |
| Smoothing | Prevents zero probabilities for unseen features |
| `fit()` | Train the model |
| `predict()` | Predict the class |
| `predict_proba()` | Return estimated class probabilities |
| Pipeline | Connects preprocessing and model steps |

---

## 10. Limitations and responsible use

- Ten messages are only for learning the algorithm.
- This is not a production spam filter.
- The training examples are simplified and may create biased predictions.
- Spam detection should be evaluated using a larger, representative dataset.
- A real application should consider false positives: legitimate messages incorrectly marked as spam.
- Do not assume a high model probability guarantees a correct classification.

---

## 11. Final teaching summary

1. Level 1: We write keyword rules manually.
2. Level 2: We count words and manually calculate probability scores.
3. Level 3: Scikit-learn learns word statistics from labelled messages.
4. Bayes' theorem updates the probability of a class using evidence.
5. The "naive" assumption treats features as conditionally independent given the class.
6. MultinomialNB is commonly used for word-count features; BernoulliNB is used for binary presence/absence features.
