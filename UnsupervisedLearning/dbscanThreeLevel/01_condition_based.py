"""
LEVEL 1: HUMAN-WRITTEN CUSTOMER GROUPING RULES

Purpose:
    Group customers using simple conditions written by a human.

This is NOT machine learning. We decide the rules ourselves.

Dataset:
    Each customer has:
      - visits_per_month
      - monthly_spend (in thousands)

Run:
    python 01_condition_based.py
"""

customers = [
    [2, 1.2],
    [3, 1.5],
    [4, 1.8],
    [5, 2.0],
    [8, 5.5],
    [9, 6.0],
    [10, 6.5],
    [4, 8.5],  # unusual customer: may be an outlier
]

def assign_group(visits, spend):
    # These thresholds are invented by us.
    if visits <= 5 and spend <= 2.5:
        return "Low activity / low spend"
    elif visits >= 7 and spend >= 5:
        return "High activity / high spend"
    else:
        return "Other"

print("LEVEL 1: HUMAN-WRITTEN RULES")
print("-" * 55)

for number, customer in enumerate(customers, start=1):
    visits, spend = customer
    group = assign_group(visits, spend)
    print(
        f"Customer {number}: visits={visits}, "
        f"spend={spend}k -> {group}"
    )

print("\nTry changing the conditions. The computer follows only your rules.")
