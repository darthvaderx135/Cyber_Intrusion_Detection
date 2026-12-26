
import pandas as pd
import joblib
import os

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline

# NSL-KDD column names
columns = [
    "duration", "protocol_type", "service", "flag",
    "src_bytes", "dst_bytes", "land", "wrong_fragment",
    "urgent", "hot", "num_failed_logins", "logged_in",
    "num_compromised", "root_shell", "su_attempted",
    "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds",
    "is_host_login", "is_guest_login", "count",
    "srv_count", "serror_rate", "srv_serror_rate",
    "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate",
    "dst_host_count", "dst_host_srv_count",
    "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate",
    "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate",
    "dst_host_rerror_rate", "dst_host_srv_rerror_rate",
    "label", "difficulty"
]

# Load datasets
train = pd.read_csv("data/KDDTrain+.txt", names=columns, header=None)
test = pd.read_csv("data/KDDTest+.txt", names=columns, header=None)

# Create binary target: Normal = 0, Attack = 1
y_train = (train["label"] != "normal").astype(int)
y_test = (test["label"] != "normal").astype(int)

# Remove target and difficulty from input features
X_train = train.drop(columns=["label", "difficulty"])
X_test = test.drop(columns=["label", "difficulty"])

# Identify numerical and categorical columns
categorical_cols = ["protocol_type", "service", "flag"]
numerical_cols = [
    col for col in X_train.columns
    if col not in categorical_cols
]

# Build preprocessing pipeline
preprocessor = ColumnTransformer(
    transformers=[
        ("numeric", StandardScaler(), numerical_cols),
        ("categorical", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ]
)

# Fit ONLY on training data
X_train_processed = preprocessor.fit_transform(X_train)

# Transform test data using training-fitted pipeline
X_test_processed = preprocessor.transform(X_test)

# Create models folder
os.makedirs("models", exist_ok=True)

# Save preprocessor
joblib.dump(preprocessor, "models/preprocessor.pkl")

# Save processed datasets
joblib.dump(X_train_processed, "data/X_train_processed.pkl")
joblib.dump(X_test_processed, "data/X_test_processed.pkl")
joblib.dump(y_train, "data/y_train.pkl")
joblib.dump(y_test, "data/y_test.pkl")

print("PREPROCESSING COMPLETED")
print("----------------------------")
print("Training data shape:", X_train_processed.shape)
print("Testing data shape:", X_test_processed.shape)
print("Training labels:", y_train.shape)
print("Testing labels:", y_test.shape)
print("Numerical features:", len(numerical_cols))
print("Categorical features:", len(categorical_cols))
print("Preprocessor saved successfully!")
