
import pandas as pd

# Read classroom inventory
rooms = pd.read_csv("classroom_inventory.csv")

# Display all classrooms
print("University Classroom Inventory:")
print(rooms)

# Display total number of classrooms
print("\nTotal Classrooms:", len(rooms))
