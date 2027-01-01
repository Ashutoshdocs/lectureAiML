# Level 3: Multinomial Naive Bayes — Spam Email Classifier

A beginner-friendly teaching guide for the Python program `03_sklearn_naive_bayes.py`.

This practical builds a real text-classification model using **Scikit-learn**. The program learns from labelled messages and predicts whether a new message is **SPAM** or **NOT SPAM**.

---

## 1. What will we build?

We will train a machine-learning model using ten example messages:

- Four messages are labelled `1` — SPAM.
- Six messages are labelled `0` — NOT SPAM.

When a user enters a new message, the program:

1. Converts the message into numerical word counts.
2. Passes those counts to a trained Multinomial Naive Bayes classifier.
3. Predicts SPAM or NOT SPAM.
4. Displays the model's estimated probability for each class.
5. Shows the vocabulary learned from the training messages.

> **Important:** This is a small classroom dataset to demonstrate the workflow. It is not a production-ready spam filter. Real spam detection requires a much larger, more varied dataset and careful testing.

## 2. Requirements and execution

### Install Scikit-learn

```bash
python -m pip install scikit-learn
```

### Run the program

Save the supplied Python code as:

```text
03_sklearn_naive_bayes.py
```

Run:

```bash
python 03_sklearn_naive_bayes.py
```

No separate NumPy, pandas, or plotting installation is required for this script.

---

## 3. Understand the problem: text is not directly understood by the model

A person can read:

```text
win money now
```

and understand that it looks promotional. A machine-learning algorithm needs numerical input.

The computer cannot directly calculate probabilities from ordinary words. We therefore need a way to represent text as numbers.

This program uses **CountVectorizer**.

For example, suppose the vocabulary contains these words:

```text
free, meeting, money, project, win
```

A message can be represented by counting how often each vocabulary word appears.

| Message | free | meeting | money | project | win |
|---|---:|---:|---:|---:|---:|
| `win money now` | 0 | 0 | 1 | 0 | 1 |
| `free gift today` | 1 | 0 | 0 | 0 | 0 |
| `project meeting tomorrow` | 0 | 1 | 0 | 1 | 0 |

This is called a **bag-of-words representation**.

The representation records word occurrence counts. It does not understand grammar, word order, or the full meaning of a sentence.

---

## 4. What is Naive Bayes?

Naive Bayes is a family of supervised machine-learning algorithms based on **Bayes' theorem**.

It is commonly used for text classification tasks such as:

- Spam versus non-spam email detection.
- Sentiment classification.
- Topic classification.
- Message categorisation.

The word *supervised* means that the training examples already have labels. The model learns from the messages and their correct categories.

### Bayes' theorem

Bayes' theorem calculates the probability of a class when some evidence is observed:

$$
P(C \mid X) = \frac{P(X \mid C)P(C)}{P(X)}
$$

Where:

| Symbol | Meaning |
|---|---|
| \(C\) | A class, such as SPAM |
| \(X\) | The observed evidence, such as words in a message |
| \(P(C)\) | Prior probability of the class |
| \(P(X \mid C)\) | Probability of observing the evidence if the class is true |
| \(P(C \mid X)\) | Posterior probability: probability of the class after seeing the evidence |
| \(P(X)\) | Overall probability of observing the evidence |

For this practical, the classes are:

- \(C = 1\): SPAM
- \(C = 0\): NOT SPAM

The model estimates how likely the words in a new message are under each class.

### Why is it called "Naive"?

A message can contain multiple words. Naive Bayes makes a simplifying assumption that the words are conditionally independent once the class is known.

For example, it treats the evidence from `free` and `prize` as separate word contributions when estimating the probability of SPAM.

In real language, words are not truly independent. For example, `free prize` is a phrase whose meaning depends on the combination of words. The independence assumption is a simplification that makes the model efficient and often useful.

---

## 5. Why Multinomial Naive Bayes?

There are different Naive Bayes variants. This program uses:

```python
MultinomialNB
```

Multinomial Naive Bayes is suitable for discrete count features, such as:

- How many times a word appears.
- How many times a term appears in a document.
- Word-frequency counts.

That is why it works naturally with `CountVectorizer`.

The general idea is:

1. Learn how frequently each class occurs in the training data.
2. Learn how frequently each word occurs for each class.
3. For a new message, combine the evidence from its words.
4. Compare the estimated class probabilities and select the most likely class.

---

## 6. The mathematics behind the practical

Suppose a message contains the words:

```text
free prize
```

We want to compare:

$$
P(\text{SPAM} \mid \text{free, prize})
$$

with:

$$
P(\text{NOT SPAM} \mid \text{free, prize})
$$

Under the Naive Bayes independence assumption:

$$
P(X \mid C) \approx \prod_{i=1}^{n} P(w_i \mid C)
$$

For two words:

$$
P(\text{free, prize} \mid C)
\approx
P(\text{free} \mid C)P(\text{prize} \mid C)
$$

The classifier combines this likelihood with the prior probability of the class:

$$
P(C \mid X) \propto P(C)\prod_{i=1}^{n}P(w_i \mid C)
$$

The proportional symbol means that the expression is calculated up to a common normalising factor. The model normalises the class scores to produce probability estimates.

### What does alpha = 1.0 mean?

The code uses:

```python
MultinomialNB(alpha=1.0)
```

`alpha` controls **Laplace smoothing**.

Imagine that a particular word has never appeared in the SPAM training messages. Without smoothing, its estimated probability for SPAM could become zero. Multiplying by zero would make the whole class likelihood zero.

Smoothing adds a small count to every word so that unseen words do not automatically make a class probability zero.

A simplified word-probability formula is:

$$
P(w_i \mid C) =
\frac{N_{i,C}+\alpha}
{N_C+\alpha V}
$$

Where:

- \(N_{i,C}\) = count of word \(i\) in documents belonging to class \(C\).
- \(N_C\) = total word counts for class \(C\).
- \(V\) = number of unique words in the vocabulary.
- \(\alpha\) = smoothing parameter.

With `alpha=1.0`, one is added to each word count. This is called Laplace smoothing.

A smaller alpha applies less smoothing; a larger alpha applies more. The best value depends on the dataset and should be selected using validation rather than guesswork.

---

## 7. Understand the Python program step by step

### Step 1: Import the required classes and function

```python
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline
```

**`CountVectorizer`**

- Reads text documents.
- Builds a vocabulary of unique words.
- Converts each document into a vector of word counts.

**`MultinomialNB`**

- Implements the Multinomial Naive Bayes classification algorithm.
- Learns class priors and word probabilities from labelled examples.
- Predicts the class of new word-count vectors.

**`make_pipeline`**

- Connects multiple machine-learning steps into one object.
- Ensures that the same text conversion process is applied during training and prediction.
- In this program, it connects `CountVectorizer` to `MultinomialNB`.

### Step 2: Create the training messages

```python
messages = [
    "win money now",
    "claim your free prize",
    "free gift today",
    "winner claim cash prize",
    "meeting schedule today",
    "project meeting tomorrow",
    "please review project",
    "team meeting at office",
    "project update attached",
    "please call me tomorrow",
]
```

Each string is one training example.

The first four messages contain words that we have deliberately chosen as examples of spam-like content. The remaining six are examples of ordinary work-related messages.

The model does not know these categories from the words alone. We provide the correct labels separately.

### Step 3: Create the labels

```python
labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]
```

Each label corresponds to the message at the same position.

| Message number | Example message | Label | Meaning |
|---:|---|---:|---|
| 1 | `win money now` | 1 | SPAM |
| 2 | `claim your free prize` | 1 | SPAM |
| 3 | `free gift today` | 1 | SPAM |
| 4 | `winner claim cash prize` | 1 | SPAM |
| 5 | `meeting schedule today` | 0 | NOT SPAM |
| 6 | `project meeting tomorrow` | 0 | NOT SPAM |
| 7 | `please review project` | 0 | NOT SPAM |
| 8 | `team meeting at office` | 0 | NOT SPAM |
| 9 | `project update attached` | 0 | NOT SPAM |
| 10 | `please call me tomorrow` | 0 | NOT SPAM |

The order matters: `messages[0]` must have the label `labels[0]`, and so on.

The labels are:

- `1` = SPAM
- `0` = NOT SPAM

### Step 4: Build the pipeline

```python
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB(alpha=1.0)
)
```

This creates a two-step machine-learning workflow.

**First step — `CountVectorizer()`**

Converts the text into word-count features.

**Second step — `MultinomialNB(alpha=1.0)`**

Learns from those numerical features and their labels.

Conceptually:

```text
Raw text
   |
   v
CountVectorizer
   |
   |  Word-count numbers
   v
MultinomialNB
   |
   v
Predicted class
```

You do not have to manually call the vectorizer and then the classifier. The pipeline handles the sequence.

### Step 5: Train the model with `fit()`

```python
model.fit(messages, labels)
```

`fit()` is the training operation.

The pipeline performs these actions:

1. `CountVectorizer` reads all ten messages.
2. It builds a vocabulary of unique tokens.
3. It converts each message into word-count numbers.
4. `MultinomialNB` receives those numbers and the labels.
5. The classifier estimates class probabilities and word probabilities.

In simple terms, `fit()` means:

> Learn patterns from these examples and their correct answers.

The model has now been trained. It can be used to classify new messages.

### Step 6: Display the classifier heading and training count

```python
print("NAIVE BAYES SPAM CLASSIFIER")
print("Training messages:", len(messages))
```

- `print()` displays information in the terminal.
- `len(messages)` returns the number of messages in the list.
- Here, the output is `10`.

### Step 7: Ask the user for a new message

```python
new_message = input("\nEnter an email message to check: ")
```

- `input()` pauses the program and waits for the user to type.
- The entered text is stored in `new_message`.
- `\n` adds a blank line before the prompt.

Example:

```text
Enter an email message to check: claim your free prize
```

The entered message is new input. It is not automatically added to the training dataset.

### Step 8: Predict the class

```python
prediction = int(model.predict([new_message])[0])
```

Break this expression into parts:

**`[new_message]`**

Scikit-learn expects a collection of documents, even if there is only one. The square brackets create a one-item list.

**`model.predict(...)`**

The pipeline:

1. Converts the new message using the vocabulary learned during training.
2. Passes the resulting word counts to Multinomial Naive Bayes.
3. Returns a predicted class label.

**`[0]`**

The prediction is returned as an array. `[0]` selects the first result because we supplied one message.

**`int(...)`**

Converts the returned value into a standard Python integer.

The final value is either:

- `1` for SPAM.
- `0` for NOT SPAM.

### Step 9: Convert the numeric label into readable text

```python
class_names = {0: "NOT SPAM", 1: "SPAM"}
print("\nPrediction:", class_names[prediction])
```

`class_names` is a Python dictionary.

It maps the numeric labels to readable names:

```python
class_names[0]  # NOT SPAM
class_names[1]  # SPAM
```

The program prints the prediction in a user-friendly format.

### Step 10: Get probability estimates

```python
probabilities = model.predict_proba([new_message])[0]
```

`predict_proba()` returns estimated probabilities for each class.

For example, the output might look like:

```text
NOT SPAM: 12.00%
SPAM: 88.00%
```

This is an illustrative example, not a guaranteed output for every message.

The model's class probabilities are ordered according to its class order, which is why the next loop uses `model.classes_`.

**Important distinction:**

- `predict()` returns the selected class.
- `predict_proba()` returns estimated probabilities for the available classes.

These probabilities are model estimates. They should not automatically be treated as perfectly calibrated real-world confidence.

### Step 11: Display each class probability

```python
for class_id, probability in zip(model.classes_, probabilities):
    print(f"{class_names[int(class_id)]}: {probability:.2%}")
```

Understand each part:

**`model.classes_`**

Contains the class labels learned by the classifier. In this example, the class order is normally `[0, 1]`.

**`zip(...)`**

Combines corresponding items from two sequences:

- Class labels.
- Their probability values.

**`for` loop**

Processes each class and its probability one at a time.

**`int(class_id)`**

Converts the class label to an integer so it can be used as a dictionary key.

**`f"..."`**

An f-string inserts Python values into text.

**`{probability:.2%}`**

Formats the number as a percentage with two decimal places.

For example, `0.875` is displayed as `87.50%`.

### Step 12: Inspect the pipeline's trained components

```python
vectorizer = model.named_steps["countvectorizer"]
classifier = model.named_steps["multinomialnb"]
```

`named_steps` allows us to access individual components inside a pipeline by their generated step names.

The names are based on the class names in lowercase:

- `"countvectorizer"` accesses the text vectorizer.
- `"multinomialnb"` accesses the Naive Bayes classifier.

This is useful for teaching and inspecting what the pipeline has learned.

### Step 13: Display the learned vocabulary

```python
print("\nWords learned by the vectorizer:")
print(vectorizer.get_feature_names_out())
```

`get_feature_names_out()` returns the vocabulary terms in the order used for the numerical feature columns.

For this dataset, words such as `win`, `money`, `free`, `meeting`, and `project` will be included.

The exact list is generated by the vectorizer. It should not be manually assumed or hardcoded.

By default, `CountVectorizer` lowercases text and uses a token pattern that generally selects words of at least two characters. Punctuation is not treated as a word.

### Step 14: Display the number of unique words

```python
print("\nNumber of features (unique words):", len(vectorizer.vocabulary_))
```

- `vectorizer.vocabulary_` is a dictionary containing the learned vocabulary and each word's feature index.
- `len(...)` counts the number of entries.
- Each unique vocabulary word becomes one feature.

For example, if the vocabulary has 20 unique words, each message is represented using 20 numerical feature positions.

### Step 15: Display the model's class order

```python
print("Class order used by the model:", classifier.classes_)
```

`classifier.classes_` contains the class labels recognised by the classifier.

This is useful because the columns returned by `predict_proba()` follow this class order.

In this example, it will normally display:

```text
[0 1]
```

Therefore:

- First probability = class `0` = NOT SPAM.
- Second probability = class `1` = SPAM.

### Step 16: Display the teaching points

```python
print("\nTeaching point:")
print("The computer learned patterns from labelled messages.")
print("CountVectorizer converts text into word-count numbers.")
print("MultinomialNB estimates class and word probabilities.")
```

These final lines summarise the machine-learning workflow.

---

## 8. End-to-end flow diagram

```text
        10 labelled training messages
                    |
                    v
          Messages + class labels
                    |
                    v
             make_pipeline()
                    |
                    v
             CountVectorizer
                    |
                    v
        Build vocabulary of words
                    |
                    v
       Convert messages into counts
                    |
                    v
              MultinomialNB
                    |
                    v
               model.fit()
                    |
                    v
          Trained spam classifier
                    |
                    |
          User enters a new message
                    |
                    v
       Pipeline applies same vocabulary
                    |
                    v
         Convert message into counts
                    |
                    v
             model.predict()
                    |
             +------+------+
             |             |
             v             v
          SPAM          NOT SPAM
                    |
                    v
         model.predict_proba()
                    |
                    v
       Display both class probabilities
```

---

## 9. Classroom experiments

Run the program several times and try messages with different words.

| Test message | What to observe |
|---|---|
| `win money now` | Uses words seen in SPAM examples |
| `free gift prize` | Uses several words seen in SPAM examples |
| `project meeting tomorrow` | Uses words seen in NOT SPAM examples |
| `please review project` | Uses words seen in NOT SPAM examples |
| `free meeting` | Combines words associated with different classes |
| `hello friend` | Contains words that may not occur in the training vocabulary |
| `urgent account verification` | Mostly or entirely unseen words in this tiny dataset |

Do not assume every message in this table must produce a particular result. The classifier uses the learned statistics, and the exact probability estimates depend on the complete training vocabulary and counts.

### Experiment 1: Try a clearly spam-like message

Input:

```text
win money now
```

Ask students:

- Which words appeared in the training data?
- Which class contained those words?
- What class did the model predict?
- What probabilities did it display?

### Experiment 2: Try a normal work message

Input:

```text
project meeting tomorrow
```

Ask students to compare the result with the previous experiment.

### Experiment 3: Mix words from both classes

Input:

```text
free project meeting
```

Discuss how evidence from different words can affect the class probabilities.

### Experiment 4: Enter words the model has never seen

Input:

```text
congratulations exclusive offer
```

Discuss the difference between an unseen word and a word that appeared frequently in one class. With this small vocabulary, unseen words do not provide the same evidence as known words.

---

## 10. Important concepts to revise

| Concept | Simple meaning |
|---|---|
| Supervised learning | Training with examples that already have correct labels |
| Feature | A measurable input given to a machine-learning model |
| Label | The correct output category |
| Vocabulary | The unique words identified in the training text |
| CountVectorizer | Converts text into numerical word counts |
| Bag of words | Represents text using word counts, without understanding word order |
| Naive Bayes | A probability-based classification method using Bayes' theorem |
| MultinomialNB | Naive Bayes variant suited to count features |
| Prior probability | Probability of a class before considering the message's words |
| Likelihood | Probability of observing the words given a class |
| Posterior probability | Probability of a class after considering the words |
| Smoothing | Prevents unseen words from forcing a class likelihood to zero |
| Pipeline | Connects preprocessing and model steps into one workflow |
| `fit()` | Learns from training data |
| `predict()` | Returns the predicted class |
| `predict_proba()` | Returns estimated probabilities for each class |

---

## 11. What are the limitations of this practical?

This practical is designed to teach the algorithm, not to deliver a reliable email security solution.

### 1. Only ten training messages

Ten examples are far too few to learn the variety of language used in real emails.

### 2. The vocabulary is very limited

A real email may contain URLs, names, numbers, spelling variations, attachments, punctuation, and many words absent from this dataset.

### 3. Bag of words ignores word order

For example, a count-based representation does not fully distinguish phrases based on their word order or grammar.

### 4. The model learns the examples, not human meaning

It does not truly understand that a message is fraudulent or harmless. It learns statistical patterns in the labelled examples.

### 5. There is no independent test dataset

The script trains on all ten messages and then predicts user-entered text. It does not measure accuracy on a separate test set.

### 6. Probabilities are not guarantees

A displayed probability is an estimate produced by the model. It does not guarantee that an email is spam or safe.

### 7. Real spam filtering needs additional engineering

A practical system may need larger datasets, train/test splits, validation, precision and recall analysis, handling of class imbalance, text cleaning, monitoring, and a process for updating the model.

---

## 12. Useful improvements for the next level

You can extend this practical gradually:

1. Add more labelled spam and non-spam messages.
2. Split the data into training and testing sets using `train_test_split`.
3. Measure performance using accuracy, precision, recall, F1-score, and a confusion matrix.
4. Compare `CountVectorizer` with `TfidfVectorizer`.
5. Experiment with different `alpha` values.
6. Save and load a trained pipeline using an appropriate model-persistence method.
7. Build a small web interface where a user can enter a message.

For spam detection, precision and recall are especially useful:

- **Precision:** Of the messages predicted as spam, how many really are spam?
- **Recall:** Of all actual spam messages, how many did the model identify?

A false positive is a legitimate message incorrectly marked as spam. A false negative is a spam message incorrectly marked as legitimate. In a real email system, both errors matter.

---

## 13. Quick revision: the complete Python workflow

| Python statement | Purpose |
|---|---|
| `CountVectorizer()` | Converts text into word-count features |
| `MultinomialNB(alpha=1.0)` | Creates the Naive Bayes classifier with smoothing |
| `make_pipeline(...)` | Connects text conversion and classification |
| `model.fit(messages, labels)` | Learns from labelled messages |
| `input(...)` | Reads a new message from the user |
| `model.predict([new_message])` | Predicts the message category |
| `model.predict_proba([new_message])` | Returns estimated probabilities |
| `model.named_steps[...]` | Retrieves a pipeline component |
| `get_feature_names_out()` | Displays the vocabulary feature names |
| `vocabulary_` | Provides the learned vocabulary mapping |
| `classes_` | Displays the model's class labels |

## Final takeaway

The key lesson is that a machine-learning text classifier needs numerical features. In this practical:

- **CountVectorizer** converts words into word-count numbers.
- **MultinomialNB** learns statistical relationships between those counts and the labels.
- **Pipeline** connects the conversion and classification steps.
- **fit()** trains the model.
- **predict()** chooses SPAM or NOT SPAM.
- **predict_proba()** displays the estimated probability for each class.

The computer is not following a manually written rule such as “if the message contains the word free, mark it as spam.” It is learning word-frequency patterns from labelled examples.
