
import joblib
import os
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Load preprocessed datasets
X_train = joblib.load("data/X_train_processed.pkl")
X_test = joblib.load("data/X_test_processed.pkl")

y_train = joblib.load("data/y_train.pkl")
y_test = joblib.load("data/y_test.pkl")

# Create models folder
os.makedirs("models", exist_ok=True)
os.makedirs("reports", exist_ok=True)

# Define machine learning models
models = {
    "Logistic Regression": LogisticRegression(
        max_iter=1000,
        class_weight="balanced"
    ),

    "Decision Tree": DecisionTreeClassifier(
        random_state=42,
        class_weight="balanced"
    ),

    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42,
        n_jobs=-1,
        class_weight="balanced"
    )
}

results = []

print("\nMACHINE LEARNING MODEL TRAINING")
print("=" * 50)

# Train and evaluate each model
for name, model in models.items():

    print(f"\nTraining {name}...")

    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1
    })

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    # Save trained model
    filename = name.lower().replace(" ", "_") + ".pkl"
    joblib.dump(model, os.path.join("models", filename))

    print(f"Saved: models/{filename}")

    # Save classification report
    report = classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    )

    report_filename = name.lower().replace(" ", "_") + "_report.txt"

    with open(os.path.join("reports", report_filename), "w") as file:
        file.write(report)

    # Save confusion matrix
    cm = confusion_matrix(y_test, predictions)

    cm_df = pd.DataFrame(
        cm,
        index=["Actual Normal", "Actual Attack"],
        columns=["Predicted Normal", "Predicted Attack"]
    )

    cm_df.to_csv(
        os.path.join(
            "reports",
            name.lower().replace(" ", "_") + "_confusion_matrix.csv"
        )
    )

# Display comparison
results_df = pd.DataFrame(results)

print("\n\nMODEL COMPARISON")
print("=" * 70)
print(results_df.to_string(index=False))

# Save comparison results
results_df.to_csv("reports/model_comparison.csv", index=False)

print("\nAll models trained and saved successfully!")
