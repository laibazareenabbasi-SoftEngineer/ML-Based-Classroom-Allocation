
import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.tree import plot_tree
# ==========================================
# STEP 1: PAGE CONFIGURATION
# ==========================================

st.set_page_config(
    page_title="Classroom Allocation Assistant",
    page_icon="🏫",
    layout="wide"
)


# ==========================================
# STEP 2: LOAD TRAINED ML MODEL
# ==========================================

@st.cache_resource
def load_model():
    return joblib.load("classroom_model.pkl")


model = load_model()


# ==========================================
# STEP 3: LOAD CSV FILES
# ==========================================

@st.cache_data
def load_data():

    rooms = pd.read_csv("classroom_inventory.csv")
    bookings = pd.read_csv("classroom_bookings.csv")

    return rooms, bookings


rooms, bookings = load_data()


# ==========================================
# STEP 4: APPLICATION TITLE
# ==========================================

st.title("🏫 Classroom Allocation Assistant")

st.write(
    "Machine Learning-Based Classroom Management System"
)


# ==========================================
# STEP 5: SIDEBAR NAVIGATION
# ==========================================

st.sidebar.title("🏫 Navigation")

page = st.sidebar.radio(
    "Select a Page",
    [
        "Dashboard",
        "Find Classroom",
        "Booking History",
        "Classroom Inventory",
        "ML Model Analysis"
    ]
)

st.sidebar.divider()

st.sidebar.info(
    "Classroom Allocation Assistant\n\n"
    "Decision Tree Machine Learning Model"
)


# ==========================================
# STEP 6: CHECK CLASSROOM AVAILABILITY
# ==========================================

def check_availability(
    room_id,
    date_string,
    start_string,
    end_string,
    current_bookings
):

    room_bookings = current_bookings[
        (current_bookings["room_id"] == room_id) &
        (current_bookings["date"] == date_string)
    ]

    for _, booking in room_bookings.iterrows():

        if (
            start_string < booking["end_time"]
            and end_string > booking["start_time"]
        ):

            return False

    return True


# ==========================================
# PAGE 1: DASHBOARD
# ==========================================

if page == "Dashboard":

    st.header("📊 Admin Dashboard")

    st.write(
        "Overview of classroom inventory and booking statistics."
    )

    dashboard_rooms = rooms
    dashboard_bookings = bookings

    total_classrooms = len(dashboard_rooms)
    total_bookings = len(dashboard_bookings)

    total_capacity = dashboard_rooms[
        "room_capacity"
    ].sum()

    total_computers = dashboard_rooms[
        "computers_available"
    ].sum()

    # Display statistics

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Classrooms",
        total_classrooms
    )

    col2.metric(
        "Total Bookings",
        total_bookings
    )

    col3, col4 = st.columns(2)

    col3.metric(
        "Total Seating Capacity",
        int(total_capacity)
    )

    col4.metric(
        "Total Computers",
        int(total_computers)
    )

    st.divider()

    # Booking chart

    st.subheader("📅 Booking Statistics")

    if total_bookings > 0:

        booking_counts = (
            dashboard_bookings["room_id"]
            .value_counts()
            .reset_index()
        )

        booking_counts.columns = [
            "Classroom ID",
            "Number of Bookings"
        ]

        st.bar_chart(
            booking_counts,
            x="Classroom ID",
            y="Number of Bookings"
        )

    else:

        st.info("No booking statistics available yet.")

    # Inventory overview

    st.divider()

    st.subheader("🏫 Classroom Overview")

    st.dataframe(
        dashboard_rooms,
        use_container_width=True,
        hide_index=True
    )


# ==========================================
# PAGE 2: FIND CLASSROOM
# ==========================================

elif page == "Find Classroom":

    st.header("🔍 Find Suitable Classroom")

    st.write(
        "Enter your course requirements and schedule "
        "to find suitable classrooms."
    )

    # ------------------------------------------
    # TEACHER COURSE REQUIREMENTS
    # ------------------------------------------

    st.subheader("Course Requirements")

    course_name = st.text_input(
        "Course Name",
        placeholder="e.g. Artificial Intelligence"
    )

    students = st.number_input(
        "Number of Students",
        min_value=1,
        max_value=500,
        value=35
    )

    projector_required = st.selectbox(
        "Projector Required?",
        ["Yes", "No"]
    )

    computers_required = st.number_input(
        "Number of Computers Required",
        min_value=0,
        max_value=200,
        value=0
    )

    required_room_type = st.selectbox(
        "Required Room Type",
        ["Lecture Room", "Computer Lab"]
    )

    # ------------------------------------------
    # SCHEDULE REQUIREMENTS
    # ------------------------------------------

    st.divider()

    st.subheader("Schedule Requirements")

    requested_date = st.date_input(
        "Select Date"
    )

    col1, col2 = st.columns(2)

    with col1:

        requested_start = st.time_input(
            "Start Time",
            value=pd.to_datetime("09:00").time()
        )

    with col2:

        requested_end = st.time_input(
            "End Time",
            value=pd.to_datetime("11:00").time()
        )

    # ------------------------------------------
    # FIND CLASSROOM BUTTON
    # ------------------------------------------

    st.divider()

    if st.button("Find Classrooms", type="primary"):

        # Clear previous results

        st.session_state.pop("recommendations", None)
        st.session_state.pop("booking_details", None)
        st.session_state.pop("selected_room_id", None)

        if not course_name.strip():

            st.error("Please enter the course name.")

        elif requested_start >= requested_end:

            st.error(
                "End time must be later than start time."
            )

        else:

            projector_value = int(
                projector_required == "Yes"
            )

            date_string = requested_date.strftime("%Y-%m-%d")
            start_string = requested_start.strftime("%H:%M")
            end_string = requested_end.strftime("%H:%M")

            suitable_rooms = []

            # ------------------------------------------
            # CHECK EACH CLASSROOM
            # ------------------------------------------

            for _, room in rooms.iterrows():

                room_id = room["room_id"]

                is_available = check_availability(
                    room_id,
                    date_string,
                    start_string,
                    end_string,
                    bookings
                )

                if not is_available:
                    continue

                # Create ML features

                capacity_sufficient = int(
                    room["room_capacity"] >= students
                )

                projector_satisfied = int(
                    projector_value == 0
                    or room["projector_available"] == 1
                )

                computers_sufficient = int(
                    room["computers_available"] >= computers_required
                )

                room_type_match = int(
                    str(room["room_type"]).strip().lower()
                    == required_room_type.strip().lower()
                )

                # Prepare model input

                input_data = pd.DataFrame([{

                    "capacity_sufficient": capacity_sufficient,

                    "projector_satisfied": projector_satisfied,

                    "computers_sufficient": computers_sufficient,

                    "room_type_match": room_type_match

                }])

                # Predict suitability

                prediction = model.predict(input_data)[0]

                if prediction == 1:

                    suitable_rooms.append(room.to_dict())

            # ------------------------------------------
            # RANK CLASSROOMS
            # ------------------------------------------

            if len(suitable_rooms) == 0:

                st.error(
                    "Sorry! No suitable classroom is available."
                )

            else:

                suitable_df = pd.DataFrame(suitable_rooms)

                suitable_df = suitable_df.sort_values(
                    by="room_capacity"
                ).reset_index(drop=True)

                # Save results in session state

                st.session_state["recommendations"] = suitable_df

                st.session_state["booking_details"] = {

                    "course_name": course_name.strip(),

                    "date": date_string,

                    "start_time": start_string,

                    "end_time": end_string

                }

    # ------------------------------------------
    # DISPLAY RECOMMENDATIONS
    # ------------------------------------------

    if "recommendations" in st.session_state:

        suitable_df = st.session_state["recommendations"]

        booking_details = st.session_state["booking_details"]

        st.divider()

        st.success(
            f"{len(suitable_df)} suitable classroom(s) found!"
        )

        st.subheader("Classroom Recommendations")

        for index, room in suitable_df.iterrows():

            with st.container(border=True):

                if index == 0:

                    st.subheader("⭐ Best Match")

                else:

                    st.subheader(
                        f"Recommendation {index + 1}"
                    )

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        "**Classroom:**",
                        room["room_name"]
                    )

                    st.write(
                        "**Room ID:**",
                        room["room_id"]
                    )

                    st.write(
                        "**Capacity:**",
                        room["room_capacity"]
                    )

                with col2:

                    st.write(
                        "**Room Type:**",
                        room["room_type"]
                    )

                    st.write(
                        "**Projector:**",
                        "Yes" if room["projector_available"] == 1 else "No"
                    )

                    st.write(
                        "**Computers:**",
                        room["computers_available"]
                    )

        # ------------------------------------------
        # CLASSROOM SELECTION
        # ------------------------------------------

        st.divider()

        st.subheader("Select Classroom")

        room_options = suitable_df["room_id"].tolist()

        selected_room_id = st.selectbox(
            "Choose your preferred classroom",

            room_options,

            format_func=lambda room_id: (
                f"{room_id} - "
                f"{suitable_df.loc[
                    suitable_df['room_id'] == room_id,
                    'room_name'
                ].iloc[0]}"
            ),

            key="selected_room_id"
        )

        selected_room = suitable_df[
            suitable_df["room_id"] == selected_room_id
        ].iloc[0]

        # ------------------------------------------
        # BOOKING DETAILS
        # ------------------------------------------

        st.divider()

        st.subheader("Booking Confirmation")

        st.write(
            "**Course:**",
            booking_details["course_name"]
        )

        st.write(
            "**Classroom:**",
            selected_room["room_name"]
        )

        st.write(
            "**Date:**",
            booking_details["date"]
        )

        st.write(
            "**Time:**",
            booking_details["start_time"],
            "to",
            booking_details["end_time"]
        )

        # ------------------------------------------
        # CONFIRM BOOKING
        # ------------------------------------------

        if st.button(
            "Confirm Booking",
            type="primary"
        ):

            latest_bookings = pd.read_csv(
                "classroom_bookings.csv"
            )

            still_available = check_availability(
                selected_room_id,
                booking_details["date"],
                booking_details["start_time"],
                booking_details["end_time"],
                latest_bookings
            )

            if not still_available:

                st.error(
                    "This classroom has just been booked. "
                    "Please find classrooms again."
                )

                st.session_state.pop("recommendations", None)
                st.session_state.pop("booking_details", None)

            else:

                # Generate booking ID

                existing_numbers = (
                    latest_bookings["booking_id"]
                    .astype(str)
                    .str.extract(r"(\d+)$")[0]
                    .dropna()
                    .astype(int)
                )

                new_booking_number = (
                    existing_numbers.max() + 1
                    if len(existing_numbers) > 0
                    else 1
                )

                booking_id = f"B{new_booking_number:03d}"

                # Create booking record

                new_booking = pd.DataFrame([{

                    "booking_id": booking_id,

                    "room_id": selected_room_id,

                    "date": booking_details["date"],

                    "start_time": booking_details["start_time"],

                    "end_time": booking_details["end_time"],

                    "course_name": booking_details["course_name"]

                }])

                # Save to CSV

                updated_bookings = pd.concat(
                    [latest_bookings, new_booking],
                    ignore_index=True
                )

                updated_bookings.to_csv(
                    "classroom_bookings.csv",
                    index=False
                )

                # Refresh cached data

                load_data.clear()

                st.session_state.pop("recommendations", None)
                st.session_state.pop("booking_details", None)

                st.session_state["booking_success"] = {

                    "booking_id": booking_id,

                    "room_name": selected_room["room_name"],

                    "course_name": booking_details["course_name"],

                    "date": booking_details["date"],

                    "start_time": booking_details["start_time"],

                    "end_time": booking_details["end_time"]

                }

                st.rerun()

    # Display confirmation after rerun

    if "booking_success" in st.session_state:

        details = st.session_state["booking_success"]

        st.success("🎉 Booking Confirmed Successfully!")

        st.write("**Booking ID:**", details["booking_id"])
        st.write("**Classroom:**", details["room_name"])
        st.write("**Course:**", details["course_name"])
        st.write("**Date:**", details["date"])
        st.write(
            "**Time:**",
            details["start_time"],
            "to",
            details["end_time"]
        )

        st.info(
            "Your booking has been saved in classroom_bookings.csv."
        )

        if st.button("Dismiss Confirmation"):

            st.session_state.pop("booking_success", None)
            st.rerun()


# ==========================================
# PAGE 3: BOOKING HISTORY
# ==========================================

elif page == "Booking History":

    st.header("📋 Booking History")

    st.write(
        "View all confirmed classroom bookings."
    )

    # Read latest booking records

    booking_history = pd.read_csv(
        "classroom_bookings.csv"
    )

    if len(booking_history) == 0:

        st.info("No bookings have been made yet.")

    else:

        st.metric(
            "Total Confirmed Bookings",
            len(booking_history)
        )

        st.subheader("All Confirmed Bookings")

        st.dataframe(
            booking_history,
            use_container_width=True,
            hide_index=True
        )


# ==========================================
# PAGE 4: CLASSROOM INVENTORY
# ==========================================

elif page == "Classroom Inventory":

    st.header("🏫 Classroom Inventory")

    st.write(
        "View all classrooms and their available facilities."
    )

    st.metric(
        "Total Classrooms",
        len(rooms)
    )

    st.dataframe(
        rooms,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    st.subheader("Classroom Capacity Overview")

    st.bar_chart(
        rooms,
        x="room_name",
        y="room_capacity"
    )

    st.subheader("Classroom Type Distribution")

    room_type_counts = (
        rooms["room_type"]
        .value_counts()
        .reset_index()
    )

    room_type_counts.columns = [
        "Room Type",
        "Number of Classrooms"
    ]

    st.bar_chart(
        room_type_counts,
        x="Room Type",
        y="Number of Classrooms"
    )

# ==========================================
# PAGE 5: ML MODEL ANALYSIS
# ==========================================

elif page == "ML Model Analysis":

    st.header("🤖 Machine Learning Model Analysis")

    st.write(
        "Analyze the Decision Tree model used "
        "for classroom suitability prediction."
    )

    # ==========================================
    # LOAD TRAINING DATASET
    # ==========================================

    dataset = pd.read_csv("classroom_dataset_2000.csv")

    feature_names = [
        "capacity_sufficient",
        "projector_satisfied",
        "computers_sufficient",
        "room_type_match"
    ]

    X = dataset[feature_names]
    y = dataset["suitable"]

    # ==========================================
    # EVALUATE EXISTING TRAINED MODEL
    # ==========================================

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    # ==========================================
    # MODEL PERFORMANCE
    # ==========================================

    st.divider()

    st.subheader("📊 Model Performance")

    col1, col2 = st.columns(2)

    with col1:

        st.metric(
            "Model Accuracy",
            f"{accuracy * 100:.2f}%"
        )

    with col2:

        st.metric(
            "Total Testing Records",
            len(X_test)
        )

    st.write(
        "**Algorithm:** Decision Tree Classifier"
    )

    st.write(
        "**Training Records:**",
        len(X_train)
    )

    st.write(
        "**Testing Records:**",
        len(X_test)
    )

    # ==========================================
    # CLASSIFICATION REPORT
    # ==========================================

    st.divider()

    st.subheader("📋 Classification Report")

    report = classification_report(
        y_test,
        predictions,
        target_names=["Unsuitable", "Suitable"],
        output_dict=True,
        zero_division=0
    )

    report_df = pd.DataFrame(report).transpose()

    st.dataframe(
        report_df.round(2),
        use_container_width=True
    )

    # ==========================================
    # CONFUSION MATRIX
    # ==========================================

    st.divider()

    st.subheader("🎯 Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        predictions,
        labels=[0, 1]
    )

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Unsuitable", "Actual Suitable"],
        columns=["Predicted Unsuitable", "Predicted Suitable"]
    )

    st.dataframe(
        cm_df,
        use_container_width=True
    )

    # Visual confusion matrix

    fig, ax = plt.subplots(figsize=(6, 4))

    ax.imshow(cm, cmap="Blues")

    ax.set_title("Decision Tree Confusion Matrix")

    ax.set_xlabel("Predicted Class")

    ax.set_ylabel("Actual Class")

    ax.set_xticks([0, 1])
    ax.set_xticklabels(["Unsuitable", "Suitable"])

    ax.set_yticks([0, 1])
    ax.set_yticklabels(["Unsuitable", "Suitable"])

    for i in range(2):
        for j in range(2):

            ax.text(
                j,
                i,
                cm[i, j],
                ha="center",
                va="center",
                color="black",
                fontsize=12
            )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ==========================================
    # FEATURE IMPORTANCE
    # ==========================================

    st.divider()

    st.subheader("📈 Feature Importance")

    importance_df = pd.DataFrame({

        "Feature": feature_names,

        "Importance": model.feature_importances_

    })

    importance_df = importance_df.sort_values(
        by="Importance",
        ascending=False
    )

    st.bar_chart(
        importance_df,
        x="Feature",
        y="Importance"
    )

    st.write("Feature Importance Values:")

    st.dataframe(
        importance_df,
        use_container_width=True,
        hide_index=True
    )

    # ==========================================
    # DECISION TREE VISUALIZATION
    # ==========================================

    st.divider()

    st.subheader("🌳 Decision Tree Visualization")

    st.write(
        "This diagram shows how the Decision Tree "
        "makes classroom suitability predictions."
    )

    fig, ax = plt.subplots(figsize=(18, 9))

    plot_tree(
        model,
        feature_names=feature_names,
        class_names=["Unsuitable", "Suitable"],
        filled=True,
        rounded=True,
        fontsize=9,
        ax=ax
    )

    plt.tight_layout()

    st.pyplot(fig)

    plt.close(fig)

    # ==========================================
    # MODEL EXPLANATION
    # ==========================================

    st.divider()

    st.subheader("📝 Model Explanation")

    st.write(
        """
        The system uses a Decision Tree Classifier to
        predict whether a classroom is suitable.

        The model evaluates four important conditions:

        1. Capacity Sufficient:
           Checks whether classroom capacity can
           accommodate all students.

        2. Projector Satisfied:
           Checks whether the projector requirement
           is fulfilled.

        3. Computers Sufficient:
           Checks whether enough computers are available.

        4. Room Type Match:
           Checks whether the classroom type matches
           the teacher's requirement.

        Based on these features, the model predicts
        whether the classroom is Suitable or Unsuitable.
        """
    )
