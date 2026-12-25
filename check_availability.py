
import pandas as pd

# Read classroom inventory and booking records
rooms = pd.read_csv("classroom_inventory.csv")
bookings = pd.read_csv("classroom_bookings.csv")

# Teacher's requested date and time
requested_date = "2027-01-11"
requested_start = "09:00"
requested_end = "11:00"

# Store available classrooms
available_rooms = []

# Check every classroom
for index, room in rooms.iterrows():

    room_id = room["room_id"]

    # Find bookings for this classroom on the requested date
    room_bookings = bookings[
        (bookings["room_id"] == room_id) &
        (bookings["date"] == requested_date)
    ]

    # Initially assume classroom is available
    is_available = True

    # Check whether any booking overlaps with requested time
    for booking_index, booking in room_bookings.iterrows():

        if (requested_start < booking["end_time"] and
                requested_end > booking["start_time"]):

            is_available = False
            break

    # Add classroom if it is available
    if is_available:
        available_rooms.append(room)

# Display results
print("Requested Date:", requested_date)
print("Requested Time:", requested_start, "to", requested_end)

print("\nAvailable Classrooms:")

if len(available_rooms) > 0:
    available_df = pd.DataFrame(available_rooms)
    print(available_df[["room_id", "room_name", "room_capacity"]])
else:
    print("No classrooms are available.")
