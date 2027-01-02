
import math

# ============================================================
# STEP 1: CREATE OUR DATASET
# ============================================================

# Each customer record contains:
# [Name, Height in cm, Weight in kg, Known T-shirt Size]
#
# These are customers whose T-shirt sizes are already known.
# KNN will use this historical data to predict the size
# of a new customer.

customers = [
    ["Sachin", 155, 48, "M"],
    ["Mahesh", 160, 52, "M"],
    ["Rohan", 165, 58, "M"],
    ["Vijay", 168, 62, "M"],
    ["Manohar", 175, 75, "L"],
    ["Suresh", 180, 82, "L"],
    ["Sridhar", 185, 88, "L"],
    ["Gopal", 190, 95, "L"],
]


# ============================================================
# STEP 2: GET DETAILS OF THE NEW CUSTOMER
# ============================================================

# We want to predict the T-shirt size of a new customer.
# Ask the user to enter their height and weight.

new_height = float(input("Enter height in cm: "))
new_weight = float(input("Enter weight in kg: "))


# ============================================================
# STEP 3: DEFINE K
# ============================================================

# K represents the number of nearest neighbours
# that will participate in the voting process.
#
# Here K = 3 means:
# Find the 3 customers who are closest to the new customer.
# Their known T-shirt sizes will decide the prediction.

k = 3


# ============================================================
# STEP 4: CALCULATE DISTANCE FROM EVERY CUSTOMER
# ============================================================

# Create an empty list to store calculated distances
# along with customer details.

distances = []

# Visit every customer in our existing dataset.
for customer in customers:

    # Extract individual details from the current customer.
    neighbour_name = customer[0]
    known_height = customer[1]
    known_weight = customer[2]
    known_size = customer[3]

    # Calculate the difference between the new customer's
    # height and the existing customer's height.

    height_difference = new_height - known_height

    # Calculate the difference between their weights.

    weight_difference = new_weight - known_weight

    # Calculate Euclidean distance using the formula:
    #
    # Distance = sqrt((Height Difference)^2 +
    #                 (Weight Difference)^2)
    #
    # A smaller distance means the customers are more similar
    # according to these two features.

    distance = math.sqrt(
        height_difference ** 2 + weight_difference ** 2
    )

    # Store the calculated distance and all customer details.
    #
    # This helps us identify WHICH customer has the smallest
    # distance and what their known T-shirt size is.

    distances.append((
        distance,
        neighbour_name,
        known_height,
        known_weight,
        known_size
    ))


# ============================================================
# STEP 5: SORT CUSTOMERS BASED ON DISTANCE
# ============================================================

# Sort the complete list using distance as the sorting key.
#
# item[0] represents the distance in each tuple.
#
# After sorting:
# The customer with the smallest distance comes first.
# The customer with the largest distance comes last.

distances.sort(key=lambda item: item[0])


# ============================================================
# STEP 6: SELECT THE K NEAREST NEIGHBOURS
# ============================================================

# Select only the first K records from the sorted list.
#
# Since K = 3, only the three closest customers are selected.
#
# These three customers will participate in voting.
# Other customers will not participate in the prediction.

nearest_neighbours = distances[:k]


# ============================================================
# STEP 7: DISPLAY DISTANCES OF ALL CUSTOMERS
# ============================================================

# Display every customer along with their calculated distance.
#
# This helps students understand that KNN calculates
# distances from ALL existing customers before selecting K.

print("\n--- ALL CUSTOMERS WITH DISTANCES ---")

for distance, name, height, weight, size in distances:

    print(
        f"{name:10} | "
        f"Height: {height} | "
        f"Weight: {weight} | "
        f"Size: {size} | "
        f"Distance: {distance:.2f}"
    )


# ============================================================
# STEP 8: DISPLAY THE SELECTED K NEAREST NEIGHBOURS
# ============================================================

# Initialise two counters to track the votes.
#
# Every selected customer votes for their already-known size.
#
# M = Medium
# L = Large

print("\n--- SELECTED K NEAREST NEIGHBOURS ---")

medium_votes = 0
large_votes = 0

# Loop through only the selected K nearest customers.
for distance, name, height, weight, size in nearest_neighbours:

    # Display the details of each selected neighbour.

    print(f"Name: {name}")
    print(f"Height: {height} cm")
    print(f"Weight: {weight} kg")
    print(f"Known Size: {size}")
    print(f"Distance: {distance:.2f}")
    print("-------------------------")

    # If the neighbour's known size is M,
    # increase the Medium vote counter.

    if size == "M":
        medium_votes += 1

    # Otherwise, increase the Large vote counter.

    else:
        large_votes += 1


# ============================================================
# STEP 9: COUNT THE VOTES
# ============================================================

# Display how many of the selected neighbours voted
# for each T-shirt size.

print("\n--- VOTING RESULT ---")

print("Medium votes:", medium_votes)
print("Large votes:", large_votes)


# ============================================================
# STEP 10: MAKE THE FINAL PREDICTION
# ============================================================

# Compare the votes received by both classes.
#
# If Medium gets more votes, predict M.
# If Large gets more votes, predict L.
# If both receive equal votes, return Tie.

if medium_votes > large_votes:

    prediction = "M"

elif large_votes > medium_votes:

    prediction = "L"

else:

    prediction = "Tie"


# ============================================================
# STEP 11: DISPLAY THE FINAL RESULT
# ============================================================

print("\n--- MANUAL KNN RESULT ---")

print("Suggested T-shirt size:", prediction)


# ============================================================
# IMPORTANT CONCEPT
# ============================================================

# KNN does not learn weights or coefficients like
# Linear Regression or Logistic Regression.
#
# Instead, KNN:
#
# 1. Calculates distances from existing customers.
# 2. Sorts customers based on their distances.
# 3. Selects the K nearest customers.
# 4. Counts their class votes.
# 5. Predicts the class with the majority votes.
#
# This is called a distance-based classification algorithm.
