"""
LEVEL 3: Actual Multinomial Naive Bayes using Scikit-learn.

Install:
    python -m pip install scikit-learn

Run:
    python 03_sklearn_naive_bayes.py

We use CountVectorizer to turn words into numbers and MultinomialNB
to learn word patterns for SPAM vs NOT SPAM.
"""

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import make_pipeline

# Each message is one training example.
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

# 1 = SPAM, 0 = NOT SPAM. Labels match the messages by position.
labels = [1, 1, 1, 1, 0, 0, 0, 0, 0, 0]

# Pipeline: convert text into word counts, then train Naive Bayes.
model = make_pipeline(
    CountVectorizer(),
    MultinomialNB(alpha=1.0)
)

# fit() learns vocabulary statistics and class probabilities from examples.
model.fit(messages, labels)

print("NAIVE BAYES SPAM CLASSIFIER")
print("Training messages:", len(messages))

new_message = input("\nEnter an email message to check: ")

# predict() returns 1 for SPAM or 0 for NOT SPAM.
prediction = int(model.predict([new_message])[0])
class_names = {0: "NOT SPAM", 1: "SPAM"}
print("\nPrediction:", class_names[prediction])

# Naive Bayes can provide class probability estimates.
probabilities = model.predict_proba([new_message])[0]
for class_id, probability in zip(model.classes_, probabilities):
    print(f"{class_names[int(class_id)]}: {probability:.2%}")

# Inspect the vocabulary and learned word log probabilities.
vectorizer = model.named_steps["countvectorizer"]
classifier = model.named_steps["multinomialnb"]

print("\nWords learned by the vectorizer:")
print(vectorizer.get_feature_names_out())

print("\nNumber of features (unique words):", len(vectorizer.vocabulary_))
print("Class order used by the model:", classifier.classes_)

print("\nTeaching point:")
print("The computer learned patterns from labelled messages.")
print("CountVectorizer converts text into word-count numbers.")
print("MultinomialNB estimates class and word probabilities.")
