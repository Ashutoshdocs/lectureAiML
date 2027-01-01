"""LEVEL 1: Human-written rules for spam detection.
Run: python 01_condition_based.py
"""
print("EMAIL SPAM DETECTOR - CONDITION BASED")

message = input("Enter a short email message: ").lower()

# These are manually written keyword rules, not Machine Learning.
if "win money" in message or "claim prize" in message or "free gift" in message:
    result = "SPAM"
else:
    result = "NOT SPAM"

print("\nPrediction:", result)
print("The program checks keywords written by a human. It does not learn.")
