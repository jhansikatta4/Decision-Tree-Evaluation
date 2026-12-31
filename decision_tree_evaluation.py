# Step 1: Load the Wine dataset

from sklearn.datasets import load_wine
import pandas as pd

# Load dataset
wine = load_wine()

# Convert features into a DataFrame
df = pd.DataFrame(wine.data, columns=wine.feature_names)

# Add target column
df["target"] = wine.target

# Display dataset information
print("WINE DATASET")
print("-------------------------")

print("Dataset Shape:", df.shape)

print("\nFirst 5 Records:")
print(df.head())

print("\nClass Names:")
print(wine.target_names)

print("\nClass Distribution:")
print(df["target"].value_counts().sort_index())
# Step 2: Split the dataset

from sklearn.model_selection import train_test_split

# Separate features and target
X = wine.data
y = wine.target

# First split: 80% training pool and 20% testing
X_train_full, X_test, y_train_full, y_test = train_test_split(
    X,
    y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# Second split: training and validation
X_train, X_val, y_train, y_val = train_test_split(
    X_train_full,
    y_train_full,
    test_size=0.25,
    random_state=42,
    stratify=y_train_full
)

print("\nDATASET SPLIT")
print("-------------------------")
print("Training samples:", len(X_train))
print("Validation samples:", len(X_val))
print("Testing samples:", len(X_test))
# Step 3: Train Decision Tree models

from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

depths = [1, 3, 5]

print("\nDECISION TREE COMPARISON")
print("-------------------------")

for depth in depths:

    model = DecisionTreeClassifier(
        max_depth=depth,
        random_state=42
    )

    # Train model
    model.fit(X_train, y_train)

    # Predict training and validation data
    train_predictions = model.predict(X_train)
    val_predictions = model.predict(X_val)

    # Calculate accuracy
    train_accuracy = accuracy_score(y_train, train_predictions)
    val_accuracy = accuracy_score(y_val, val_predictions)

    print(f"\nTree Depth: {depth}")
    print(f"Training Accuracy: {train_accuracy:.4f}")
    print(f"Validation Accuracy: {val_accuracy:.4f}")
    # Step 4: Hyperparameter tuning

from sklearn.model_selection import GridSearchCV

# Define parameter combinations
parameter_grid = {
    "max_depth": [1, 3, 5, None],
    "min_samples_leaf": [1, 2, 4]
}

# Create decision tree
tree = DecisionTreeClassifier(random_state=42)

# Perform cross-validation using training data only
grid_search = GridSearchCV(
    estimator=tree,
    param_grid=parameter_grid,
    cv=5,
    scoring="f1_macro"
)

# Train and compare configurations
grid_search.fit(X_train_full, y_train_full)

print("\nHYPERPARAMETER TUNING")
print("-------------------------")

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Macro F1:",
      round(grid_search.best_score_, 4))

print("\nCandidate Results:")

for params, score in zip(
    grid_search.cv_results_["params"],
    grid_search.cv_results_["mean_test_score"]
):
    print(params, ":", round(score, 4))
    # Step 5: Final model evaluation

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    f1_score
)

# Select the best model
final_model = grid_search.best_estimator_

# Predict test data
y_pred = final_model.predict(X_test)

# Calculate confusion matrix
cm = confusion_matrix(y_test, y_pred)

# Calculate macro F1-score
macro_f1 = f1_score(y_test, y_pred, average="macro")

print("\nFINAL MODEL EVALUATION")
print("-------------------------")

print("Selected Model:", grid_search.best_params_)

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(classification_report(
    y_test,
    y_pred,
    target_names=wine.target_names
))

print("Final Macro F1 Score:", round(macro_f1, 4))

# Explain one classification error
print("\nCLASSIFICATION ERROR ANALYSIS")

errors = (y_test != y_pred).nonzero()[0]

if len(errors) > 0:
    index = errors[0]

    actual = y_test[index]
    predicted = y_pred[index]

    print("Actual Class:", wine.target_names[actual])
    print("Predicted Class:", wine.target_names[predicted])
    print(
        "Observation: The model incorrectly classified "
        "one wine sample. This indicates that some wine "
        "characteristics overlap between the classes."
    )
else:
    print("No classification errors found.")
    # Step 6: Visualize confusion matrix

import matplotlib.pyplot as plt
from sklearn.metrics import ConfusionMatrixDisplay

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=wine.target_names
)

display.plot(cmap="Blues")

plt.title("Decision Tree Confusion Matrix")
plt.tight_layout()

plt.savefig("outputs/confusion_matrix.png")

plt.show()

print("\nConfusion matrix graph saved successfully.")