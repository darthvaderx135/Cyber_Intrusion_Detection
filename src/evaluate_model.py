
import joblib
import os
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)

# Load test data
X_test = joblib.load("data/X_test_processed.pkl")
y_test = joblib.load("data/y_test.pkl")

# Load trained models
models = {
    "Logistic Regression": joblib.load(
        "models/logistic_regression.pkl"
    ),
    "Decision Tree": joblib.load(
        "models/decision_tree.pkl"
    ),
    "Random Forest": joblib.load(
        "models/random_forest.pkl"
    )
}

os.makedirs("reports", exist_ok=True)

results = []

print("\nMODEL EVALUATION")
print("=" * 60)

for name, model in models.items():

    print(f"\nEvaluating: {name}")

    predictions = model.predict(X_test)

    # Calculate confusion matrix
    cm = confusion_matrix(y_test, predictions)

    tn, fp, fn, tp = cm.ravel()

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")
    print(
        classification_report(
            y_test,
            predictions,
            target_names=["Normal", "Attack"],
            zero_division=0
        )
    )

    print("True Negatives:", tn)
    print("False Positives:", fp)
    print("False Negatives:", fn)
    print("True Positives:", tp)

    results.append({
        "Model": name,
        "True Negatives": tn,
        "False Positives": fp,
        "False Negatives": fn,
        "True Positives": tp
    })

    # Plot confusion matrix
    plt.figure(figsize=(6, 5))

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Normal", "Attack"],
        yticklabels=["Normal", "Attack"]
    )

    plt.title(f"{name} - Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.tight_layout()

    filename = name.lower().replace(" ", "_")

    plt.savefig(
        f"reports/{filename}_confusion_heatmap.png",
        dpi=300
    )

    plt.close()

# Save evaluation comparison
results_df = pd.DataFrame(results)

results_df.to_csv(
    "reports/evaluation_comparison.csv",
    index=False
)

print("\nCONFUSION MATRIX COMPARISON")
print("=" * 60)
print(results_df.to_string(index=False))

print("\nEvaluation completed successfully!")
