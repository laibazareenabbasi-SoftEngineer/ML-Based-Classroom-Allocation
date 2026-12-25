
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

# STEP 1: Load the new dataset

data = pd.read_csv("classroom_dataset_2000.csv")

print("Dataset Loaded Successfully!")
print("Total Records:", len(data))

# STEP 2: Select the four important features

feature_names = [
    "capacity_sufficient",
    "projector_satisfied",
    "computers_sufficient",
    "room_type_match"
]

X = data[feature_names]
y = data["suitable"]

# STEP 3: Split the dataset

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTraining Records:", len(X_train))
print("Testing Records:", len(X_test))

# STEP 4: Create Decision Tree

model = DecisionTreeClassifier(
    random_state=42
)

# STEP 5: Train the model

model.fit(X_train, y_train)

print("\nModel Training Completed!")

# STEP 6: Evaluate the model

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)

print("\n===== Model Evaluation =====")

print("Model Accuracy:", accuracy * 100, "%")

print("\nClassification Report:")
print(classification_report(y_test, y_pred))

print("\nConfusion Matrix:")
print(confusion_matrix(y_test, y_pred))

# STEP 7: Save the model

joblib.dump(model, "classroom_model.pkl")

print("\nModel saved successfully!")

# STEP 8: Test a new classroom

new_classroom = pd.DataFrame([{
    "capacity_sufficient": 1,
    "projector_satisfied": 1,
    "computers_sufficient": 1,
    "room_type_match": 1
}])

prediction = model.predict(new_classroom)

probabilities = model.predict_proba(new_classroom)

print("\n===== New Classroom Prediction =====")

print("Unsuitable:", probabilities[0][0] * 100, "%")
print("Suitable:", probabilities[0][1] * 100, "%")

if prediction[0] == 1:
    print("Classroom is SUITABLE")
else:
    print("Classroom is NOT SUITABLE")
