# 🏫 ML-Based Classroom Allocation Assistant

An intelligent classroom recommendation and allocation system developed using **Machine Learning, Python, and Streamlit**. The system helps teachers and administrators find suitable classrooms based on course requirements, student capacity, available equipment, room type, and booking schedules.

## 📌 Project Overview

Managing classroom allocation manually can be time-consuming and may result in scheduling conflicts or inefficient classroom usage.

The **ML-Based Classroom Allocation Assistant** solves this problem by recommending suitable classrooms according to the requirements provided by teachers or administrators.

The system uses a **Decision Tree Classifier** to predict classroom suitability and provides multiple suitable options. Users can select their preferred classroom and confirm the booking through the application.

## 🎯 Project Objectives

- Automate the classroom allocation process.
- Recommend suitable classrooms according to course requirements.
- Use Machine Learning to predict classroom suitability.
- Avoid double booking and scheduling conflicts.
- Maintain a record of confirmed classroom bookings.
- Provide a simple and user-friendly interface.

## ✨ Main Features

- **Dashboard:** Overview of classroom allocation information.
- **Classroom Recommendation:** Finds suitable classrooms based on user requirements.
- **Multiple Recommendations:** Displays available suitable classroom options.
- **Smart Room Selection:** Sorts suitable rooms by capacity, prioritizing the smallest sufficient classroom.
- **Booking Confirmation:** Allows users to select and confirm a classroom.
- **Booking History:** Displays previously confirmed bookings.
- **Classroom Inventory:** Shows available classroom information.
- **ML Model Analysis:** Displays model accuracy, classification report, confusion matrix, feature importance, and Decision Tree visualization.
- **Conflict Prevention:** Checks existing bookings to avoid overlapping schedules.

## 🛠️ Technologies Used

| Technology | Purpose |
|---|---|
| Python | Main programming language |
| Pandas | Dataset and CSV handling |
| Scikit-learn | Machine Learning model |
| Decision Tree Classifier | Classroom suitability prediction |
| Streamlit | Web application interface |
| Joblib | Saving and loading trained model |
| Matplotlib | Data visualization |
| CSV | Dataset, inventory, and booking storage |

## 🤖 Machine Learning Approach

This project uses a **Decision Tree Classifier**.

The model predicts whether a classroom is suitable or unsuitable based on four input features:

1. `capacity_sufficient` – Checks whether the classroom can accommodate the required students.
2. `projector_satisfied` – Checks whether the projector requirement is fulfilled.
3. `computers_sufficient` – Checks whether enough computers are available.
4. `room_type_match` – Checks whether the classroom type matches the requested room type.

### Target Variable

- `1` = Suitable classroom
- `0` = Unsuitable classroom

### Model Training

- Total dataset records: 2,000
- Training records: 1,600
- Testing records: 400
- Algorithm: Decision Tree Classifier
- Train-test split: 80% training and 20% testing
- Random state: 42

**Reported model accuracy: 100%**

**Important:** The training dataset is synthetically generated, and its suitability labels are created using the same four features. Therefore, the reported accuracy demonstrates that the model learned the generated rules; it does not establish 100% accuracy in real-world classroom allocation.

## 📂 Project Structure

```text
MLBasedClassroomAllocation/
│
├── app.py
├── train_model.py
├── generate_classroom_dataset.py
├── classroom_model.pkl
│
├── classroom_dataset_2000.csv
├── classroom_inventory.csv
├── classroom_bookings.csv
│
├── requirements.txt
├── README.md
└── .gitignore
```

Additional project files may also be present.

## 📊 CSV Files

The project uses three CSV files:

### 1. classroom_dataset_2000.csv
Contains 2,000 synthetic records used to train and evaluate the Machine Learning model.

### 2. classroom_inventory.csv
Stores classroom details, including:
- Room ID
- Room name
- Room capacity
- Projector availability
- Number of available computers
- Room type

### 3. classroom_bookings.csv
Stores confirmed classroom bookings, including:
- Booking ID
- Room ID
- Booking date
- Start time
- End time
- Course name

## ⚙️ Installation and Setup

Follow these steps to run the project locally.

### Step 1: Clone the Repository

```bash
git clone https://github.com/YOUR-USERNAME/ML-Based-Classroom-Allocation.git
```

Replace `YOUR-USERNAME` with your GitHub username.

### Step 2: Open the Project Folder

```bash
cd ML-Based-Classroom-Allocation
```

### Step 3: Install Required Libraries

```bash
pip install -r requirements.txt
```

### Step 4: Run the Application

```bash
python -m streamlit run app.py
```

The application will open in your default web browser.

## 🖥️ How to Use

1. Open the application.
2. Navigate to the **Find Classroom** page.
3. Enter the course name.
4. Provide the number of students.
5. Select projector and computer requirements.
6. Select the required classroom type.
7. Enter the requested date and time slot.
8. View the recommended suitable classrooms.
9. Select your preferred classroom.
10. Confirm the booking.
11. Visit Booking History to view confirmed reservations.

## 📈 Model Evaluation

The application provides a model analysis page containing:

- Model accuracy
- Classification report
- Confusion matrix
- Feature importance
- Decision Tree visualization

These visualizations help explain how the trained model makes classroom suitability predictions.

## 🔒 Booking Conflict Prevention

Before recommending classrooms, the application checks existing bookings.

A classroom is considered unavailable when its existing booking overlaps with the requested time slot.

This prevents two confirmed bookings from occupying the same classroom at overlapping times.

## 🚀 Future Improvements

- Integrate a MySQL or other database system.
- Add teacher and administrator authentication.
- Introduce real institutional classroom data.
- Add automated email booking notifications.
- Deploy the application online.
- Improve model evaluation using real-world data.

## 👨‍🎓 Academic Project

**Project Title:** ML-Based Classroom Allocation Assistant

**Project Type:** Machine Learning / Artificial Intelligence

**Algorithm:** Decision Tree Classifier

**Interface:** Streamlit Web Application

**Storage:** CSV Files

**Developed By:** [Your Name]

**Institution:** [Your University / College]

## 📜 License

This project is developed for educational and academic purposes.

---

⭐ If you find this project useful, consider giving the repository a star!
