
import pandas as pd
import joblib

# Load the trained ML model
model = joblib.load("classroom_model.pkl")

# Read classroom inventory and bookings
rooms = pd.read_csv("classroom_inventory.csv")
bookings = pd.read_csv("classroom_bookings.csv")

# Get teacher requirements
print("===== Classroom Recommendation System =====")

students = int(input("Enter number of students: "))
projector_required = int(input("Projector required? (1=Yes, 0=No): "))
computers_required = int(input("Computers required? (1=Yes, 0=No): "))
required_room_type = input("Enter required room type: ")

requested_date = input("Enter date (YYYY-MM-DD): ")
requested_start = input("Enter start time (HH:MM): ")
requested_end = input("Enter end time (HH:MM): ")

# Check that the requested time is valid
if requested_start >= requested_end:
    print("\nInvalid time! End time must be later than start time.")
    exit()

# Store suitable classrooms
suitable_rooms = []

# Check every classroom
for index, room in rooms.iterrows():

    room_id = room["room_id"]

    # Check classroom availability
    room_bookings = bookings[
        (bookings["room_id"] == room_id) &
        (bookings["date"] == requested_date)
    ]

    is_available = True

    for booking_index, booking in room_bookings.iterrows():

        if (requested_start < booking["end_time"] and
                requested_end > booking["start_time"]):

            is_available = False
            break

    # Skip booked classrooms
    if not is_available:
        continue

    # Prepare classroom information for ML prediction
    room_type_match = int(
        str(room["room_type"]).strip().lower()
        == required_room_type.strip().lower()
    )

    input_data = pd.DataFrame([{
        "students": students,
        "room_capacity": room["room_capacity"],
        "projector_required": projector_required,
        "projector_available": room["projector_available"],
        "computers_required": computers_required,
        "computers_available": room["computers_available"],
        "room_type_match": room_type_match
    }])

    # Predict classroom suitability
    prediction = model.predict(input_data)[0]

    # Keep only suitable classrooms
    if prediction == 1:
        suitable_rooms.append(room)

# Recommend the best classroom
print("\n===== Recommendation Result =====")

if len(suitable_rooms) == 0:
    print("Sorry! No suitable classroom is available.")

else:
    suitable_df = pd.DataFrame(suitable_rooms)

    # Select classroom with the smallest sufficient capacity
    suitable_df = suitable_df[
        suitable_df["room_capacity"] >= students
    ]

    if len(suitable_df) == 0:
        print("No suitable classroom has enough capacity.")
    else:
        best_room = suitable_df.sort_values(
            by="room_capacity"
        ).iloc[0]

        print("Recommended Classroom:", best_room["room_name"])
        print("Room ID:", best_room["room_id"])
        print("Capacity:", best_room["room_capacity"])
        print("Room Type:", best_room["room_type"])
