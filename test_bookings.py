import pandas as pd

# Read classroom bookings
bookings = pd.read_csv("classroom_bookings.csv")

# Display all bookings
print("Classroom Booking Records:")
print(bookings)

# Display total bookings
print("\nTotal Bookings:", len(bookings))