"""
LEVEL 2: Manual forest voting demonstration.
Run: python 02_manual_random_forest.py

These three decision-tree-like functions are manually written. This is NOT
a full Random Forest: it does not train trees, bootstrap rows, or randomly
select features. It demonstrates the idea of combining tree votes.
"""

def tree_1(hours, attendance, marks):
    if hours >= 3:
        if attendance >= 70:
            return "PASS"
    return "FAIL"

def tree_2(hours, attendance, marks):
    if marks >= 40 and hours >= 2:
        return "PASS"
    return "FAIL"

def tree_3(hours, attendance, marks):
    if attendance >= 80 and marks >= 35:
        return "PASS"
    if hours >= 5 and marks >= 35:
        return "PASS"
    return "FAIL"

print("MANUAL RANDOM FOREST")
hours = float(input("Study hours per day: "))
attendance = float(input("Attendance percentage: "))
marks = float(input("Previous exam marks: "))

votes = [
    tree_1(hours, attendance, marks),
    tree_2(hours, attendance, marks),
    tree_3(hours, attendance, marks),
]

for number, vote in enumerate(votes, start=1):
    print(f"Tree {number} vote: {vote}")

pass_votes = votes.count("PASS")
fail_votes = votes.count("FAIL")
final_result = "PASS" if pass_votes > fail_votes else "FAIL"

print(f"PASS votes: {pass_votes}; FAIL votes: {fail_votes}")
print("Forest prediction:", final_result)
print("A forest combines the predictions of multiple decision trees.")
