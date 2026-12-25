
import pandas as pd
import random

# STEP 1: Set random seed
random.seed(42)

# STEP 2: Create an empty dataset
data = []

# STEP 3: Generate 2000 classroom records
for i in range(2000):

    students = random.randint(10, 120)

    room_capacity = random.randint(20, 150)

    projector_required = random.randint(0, 1)
    projector_available = random.randint(0, 1)

    computers_required = random.randint(0, 60)
    computers_available = random.randint(0, 60)

    room_type_match = random.randint(0, 1)

    # STEP 4: Create meaningful features

    capacity_sufficient = int(
        room_capacity >= students
    )

    projector_satisfied = int(
        projector_required == 0
        or projector_available == 1
    )

    computers_sufficient = int(
        computers_available >= computers_required
    )

    # STEP 5: Determine classroom suitability

    suitable = int(
        capacity_sufficient == 1
        and projector_satisfied == 1
        and computers_sufficient == 1
        and room_type_match == 1
    )

    # STEP 6: Store the record

    data.append({
        "students": students,
        "room_capacity": room_capacity,
        "projector_satisfied": projector_satisfied,
        "computers_required": computers_required,
        "computers_sufficient": computers_sufficient,
        "capacity_sufficient": capacity_sufficient,
        "room_type_match": room_type_match,
        "suitable": suitable
    })

# STEP 7: Convert into DataFrame
df = pd.DataFrame(data)

# STEP 8: Shuffle records
df = df.sample(frac=1, random_state=42).reset_index(drop=True)

# STEP 9: Save dataset
df.to_csv("classroom_dataset_2000.csv", index=False)

print("New Dataset Generated Successfully!")
print("Total Records:", len(df))

print("\nDataset Columns:")
print(df.columns.tolist())

print("\nSuitability Distribution:")
print(df["suitable"].value_counts())

print("\nDataset Preview:")
print(df.head())
