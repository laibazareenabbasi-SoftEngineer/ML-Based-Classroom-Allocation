
import joblib
import pandas as pd
import matplotlib.pyplot as plt

# STEP 1: Load trained model
model = joblib.load("classroom_model.pkl")

# STEP 2: Get feature importance
importance = model.feature_importances_

# STEP 3: Create a DataFrame
feature_data = pd.DataFrame({
    "Feature": [
        "students",
        "room_capacity",
        "projector_required",
        "projector_available",
        "computers_required",
        "computers_available",
        "room_type_match"
    ],
    "Importance": importance
})

# STEP 4: Sort by importance
feature_data = feature_data.sort_values(
    by="Importance",
    ascending=False
)

print("\n===== Feature Importance =====")
print(feature_data.to_string(index=False))

# STEP 5: Create a bar chart
plt.figure(figsize=(10, 6))

plt.barh(
    feature_data["Feature"],
    feature_data["Importance"]
)

plt.xlabel("Importance")
plt.ylabel("Features")
plt.title("Decision Tree Feature Importance")

plt.gca().invert_yaxis()

plt.tight_layout()
plt.savefig("feature_importance.png", dpi=200)

plt.show()
