"""LEVEL 1: Rule-based customer segmentation (not Machine Learning).
Run: python 01_condition_based.py
"""
print("CUSTOMER SEGMENTATION - CONDITION BASED")

visits = float(input("Store visits per month: "))
spend = float(input("Monthly spend (in thousands): "))

# Human-written rules: simple and easy to understand, but inflexible.
if visits >= 7 and spend >= 8:
    segment = "HIGH ENGAGEMENT"
elif visits >= 4 or spend >= 4:
    segment = "MEDIUM ENGAGEMENT"
else:
    segment = "LOW ENGAGEMENT"

print("\nAssigned segment:", segment)
print("These are manually written rules. No model learned from data.")
