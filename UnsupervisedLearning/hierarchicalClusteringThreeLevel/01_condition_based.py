"""LEVEL 1: Human-written customer grouping rules (not Machine Learning).
Run: python 01_condition_based.py
"""
print("CUSTOMER SEGMENTATION - CONDITION BASED")

visits = float(input("Store visits per month: "))
spend = float(input("Monthly spend (in thousands): "))

# These rules are chosen by a human. No clusters are discovered from data.
if visits >= 7 and spend >= 8:
    segment = "HIGH ENGAGEMENT"
elif visits >= 4 or spend >= 4:
    segment = "MEDIUM ENGAGEMENT"
else:
    segment = "LOW ENGAGEMENT"

print("\nAssigned segment:", segment)
print("This is manual rule-based grouping, not hierarchical clustering.")
