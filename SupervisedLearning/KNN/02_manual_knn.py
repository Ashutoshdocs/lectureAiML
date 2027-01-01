"""
LEVEL 2: UNDERSTAND KNN USING DISTANCE

Problem:
    Predict T-shirt size (M or L) using height and weight.

In this version, we calculate distances ourselves:
    1. Keep a small set of known customers.
    2. Calculate the distance from the new customer to every known customer.
    3. Find the K nearest customers.
    4. Let those neighbours vote.
    5. The majority class becomes the prediction.

Run:
    python 02_manual_knn.py

Teaching note:
    We use raw Euclidean distance here so the distance formula is visible.
    Height and weight have different scales, so this simple version is
    deliberately a stepping stone. Program 3 standardizes the features.
"""

import math

# Each row: [height_cm, weight_kg, known_size]
customers = [
    [155, 48, "M"],
    [160, 52, "M"],
    [165, 58, "M"],
    [168, 62, "M"],
    [175, 75, "L"],
    [180, 82, "L"],
    [185, 88, "L"],
    [190, 95, "L"],
]

# Ask about a new customer.
new_height = float(input("Enter height in cm: "))
new_weight = float(input("Enter weight in kg: "))

# K means how many neighbours get to vote.
k = 3

# Store each distance together with the neighbour's known size.
distances = []

for customer in customers:
    known_height = customer[0]
    known_weight = customer[1]
    known_size = customer[2]

    # Euclidean distance:
    # square root of (height difference squared + weight difference squared)
    height_difference = new_height - known_height
    weight_difference = new_weight - known_weight

    distance = math.sqrt(
        height_difference ** 2 + weight_difference ** 2
    )

    distances.append((distance, known_size))

# Sort by distance: nearest customer comes first.
distances.sort(key=lambda item: item[0])

# Take the first K nearest neighbours.
nearest_neighbours = distances[:k]

# Count the votes from the nearest neighbours.
medium_votes = 0
large_votes = 0

print("\n--- NEAREST NEIGHBOURS ---")
for distance, size in nearest_neighbours:
    print(f"Distance: {distance:.2f} | Known size: {size}")

    if size == "M":
        medium_votes += 1
    else:
        large_votes += 1

# Majority vote decides the predicted size.
if medium_votes > large_votes:
    prediction = "M"
elif large_votes > medium_votes:
    prediction = "L"
else:
    prediction = "Tie"

print("\n--- MANUAL KNN RESULT ---")
print("Medium votes:", medium_votes)
print("Large votes:", large_votes)
print("Suggested T-shirt size:", prediction)

print("\nImportant:")
print("This program uses distance and neighbour voting.")
print("It does not train weights like Logistic Regression.")
