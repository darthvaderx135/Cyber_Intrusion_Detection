
import joblib
import os
import pandas as pd

from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load training data only
X_train = joblib.load("data/X_train_processed.pkl")
y_train = joblib.load("data/y_train.pkl")

# Split training data into training and validation sets
X_subtrain, X_validation, y_subtrain, y_validation = train_test_split(
    X_train,
    y_train,
    test_size=0.20,
    random_state=42,
    stratify=y_train
)

print("Training records:", X_subtrain.shape[0])
print("Validation records:", X_validation.shape[0])

# Define Decision Tree
decision_tree = DecisionTreeClassifier(
    random_state=42,
    class_weight="balanced"
)

# Hyperparameters to test
param_grid = {
    "max_depth": [10, 20, 30, None],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 5],
    "criterion": ["gini", "entropy"]
}

# Grid Search with cross-validation
grid_search = GridSearchCV(
    estimator=decision_tree,
    param_grid=param_grid,
    scoring="recall",
    cv=3,
    n_jobs=-1,
    verbose=1
)

print("\nStarting hyperparameter tuning...")

grid_search.fit(X_subtrain, y_subtrain)

# Best model
best_model = grid_search.best_estimator_

# Validation predictions
predictions = best_model.predict(X_validation)

# Evaluation
accuracy = accuracy_score(y_validation, predictions)
precision = precision_score(y_validation, predictions, zero_division=0)
recall = recall_score(y_validation, predictions, zero_division=0)
f1 = f1_score(y_validation, predictions, zero_division=0)

print("\nBEST PARAMETERS")
print(grid_search.best_params_)

print("\nVALIDATION RESULTS")
print("----------------------------")
print(f"Accuracy:  {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall:    {recall:.4f}")
print(f"F1 Score:  {f1:.4f}")

print("\nCONFUSION MATRIX")
print(confusion_matrix(y_validation, predictions))

print("\nCLASSIFICATION REPORT")
print(
    classification_report(
        y_validation,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )
)

# Save tuned model
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

joblib.dump(best_model, "models/tuned_decision_tree.pkl")

# Save tuning results
results = pd.DataFrame(grid_search.cv_results_)
results.to_csv("reports/decision_tree_tuning_results.csv", index=False)

print("\nTuned model saved successfully!")
print("Tuning results saved successfully!")
