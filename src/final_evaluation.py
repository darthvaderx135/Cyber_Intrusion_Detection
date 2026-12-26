
import joblib
import pandas as pd
import os

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)

# Load official test data
X_test = joblib.load("data/X_test_processed.pkl")
y_test = joblib.load("data/y_test.pkl")

# Load original and tuned models
models = {
    "Original Decision Tree": joblib.load(
        "models/decision_tree.pkl"
    ),
    "Tuned Decision Tree": joblib.load(
        "models/tuned_decision_tree.pkl"
    )
}

results = []

print("\nFINAL MODEL EVALUATION")
print("=" * 60)

for name, model in models.items():

    predictions = model.predict(X_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test, predictions, zero_division=0
    )
    recall = recall_score(
        y_test, predictions, zero_division=0
    )
    f1 = f1_score(
        y_test, predictions, zero_division=0
    )

    cm = confusion_matrix(y_test, predictions)

    tn, fp, fn, tp = cm.ravel()

    print(f"\n{name}")
    print("-" * 40)

    print(f"Accuracy:  {accuracy:.4f}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall:    {recall:.4f}")
    print(f"F1 Score:  {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=["Normal", "Attack"],
        zero_division=0
    ))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

# Save final comparison
os.makedirs("reports", exist_ok=True)

results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/final_model_comparison.csv",
    index=False
)

print("\nFINAL COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))

print("\nFinal evaluation completed successfully!")
