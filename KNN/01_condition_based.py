"""
LEVEL 1: CONDITION-BASED T-SHIRT SIZE PREDICTION

Problem:
    Given a customer's height and weight, suggest Medium (M) or Large (L).

This is ordinary programming:
    We write the rules ourselves. The computer does not learn from examples.

Run:
    python 01_condition_based.py
"""

# Ask for information about a new customer.
height = float(input("Enter height in cm: "))
weight = float(input("Enter weight in kg: "))

# Human-written example rules.
# These are invented for teaching, not real clothing size standards.
if height < 175 and weight < 75:
    prediction = "M"
else:
    prediction = "L"

print("\n--- CONDITION-BASED RESULT ---")
print("Suggested T-shirt size:", prediction)

print("\nWhy did the program decide this?")
print("Height < 175:", height < 175)
print("Weight < 75:", weight < 75)

print("\nImportant:")
print("We wrote the rules manually.")
print("The computer did not learn from customer examples.")
