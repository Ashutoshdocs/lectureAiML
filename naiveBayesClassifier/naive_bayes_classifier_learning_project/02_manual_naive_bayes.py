"""
LEVEL 2: Manual Naive Bayes calculation for a tiny spam example.
Run: python 02_manual_naive_bayes.py

We calculate:
    P(Spam | words) proportional to P(Spam) * P(words | Spam)

For teaching simplicity, word likelihoods are multiplied using the
Naive Bayes conditional-independence assumption and Laplace smoothing.
This is a tiny hand-built Bernoulli-style word-presence example, not
a production email classifier.
"""

# Tiny training collection: (message, label)
training_data = [
    ("win money now", "SPAM"),
    ("claim free prize", "SPAM"),
    ("free gift today", "SPAM"),
    ("meeting schedule today", "NOT_SPAM"),
    ("project meeting tomorrow", "NOT_SPAM"),
    ("please review project", "NOT_SPAM"),
]

# We use a fixed, small vocabulary so every probability can be inspected.
vocabulary = [
    "win", "money", "claim", "free", "prize", "gift",
    "meeting", "schedule", "today", "project", "tomorrow", "please", "review"
]

def tokenize(text):
    """Convert a message to a set of lowercase words."""
    return set(text.lower().split())

def train_counts(data, words):
    """Count documents and word presence separately for each class."""
    class_docs = {"SPAM": 0, "NOT_SPAM": 0}
    word_docs = {
        label: {word: 0 for word in words}
        for label in class_docs
    }

    for message, label in data:
        class_docs[label] += 1
        message_words = tokenize(message)
        for word in words:
            if word in message_words:
                word_docs[label][word] += 1

    return class_docs, word_docs

def calculate_class_score(message, label, class_docs, word_docs, words):
    """Calculate log prior + log likelihoods with Laplace smoothing."""
    total_docs = sum(class_docs.values())
    # Prior probability: how common is this class before reading the message?
    prior = class_docs[label] / total_docs
    score = __import__("math").log(prior)

    message_words = tokenize(message)

    # Bernoulli Naive Bayes considers both presence and absence of each word.
    # Smoothing avoids probabilities of exactly zero or one.
    number_of_docs_in_class = class_docs[label]
    for word in words:
        present_count = word_docs[label][word]
        probability_present = (present_count + 1) / (number_of_docs_in_class + 2)

        if word in message_words:
            score += __import__("math").log(probability_present)
        else:
            score += __import__("math").log(1 - probability_present)

    return score

class_docs, word_docs = train_counts(training_data, vocabulary)

print("MANUAL NAIVE BAYES SPAM DETECTOR")
message = input("Enter a short email message: ")

spam_score = calculate_class_score(
    message, "SPAM", class_docs, word_docs, vocabulary
)
not_spam_score = calculate_class_score(
    message, "NOT_SPAM", class_docs, word_docs, vocabulary
)

print(f"\nSPAM log score: {spam_score:.4f}")
print(f"NOT SPAM log score: {not_spam_score:.4f}")

if spam_score > not_spam_score:
    prediction = "SPAM"
else:
    prediction = "NOT SPAM"

print("Prediction:", prediction)
print("\nTeaching point:")
print("The program learns word counts from labelled examples, then compares")
print("the probability scores for each class.")
