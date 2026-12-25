
import joblib
import matplotlib.pyplot as plt
from sklearn.tree import plot_tree

# STEP 1: Load the trained Decision Tree model
model = joblib.load("classroom_model.pkl")

print("Trained model loaded successfully!")

# STEP 2: Define the feature names
feature_names = [
    "students",
    "room_capacity",
    "projector_required",
    "projector_available",
    "computers_required",
    "computers_available",
    "room_type_match"
]

# STEP 3: Create the tree visualization
plt.figure(figsize=(24, 12))

plot_tree(
    model,
    feature_names=feature_names,
    class_names=["Unsuitable", "Suitable"],
    filled=True,
    rounded=True,
    max_depth=3
)

# STEP 4: Add a title
plt.title("Decision Tree Classifier (First 3 Levels)")

# STEP 5: Save the visualization
plt.savefig(
    "decision_tree.png",
    dpi=200,
    bbox_inches="tight"
)

print("Decision Tree visualization saved as decision_tree.png")

# STEP 6: Display the visualization
plt.show()
