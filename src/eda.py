
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Project paths
DATA_DIR = Path("data")
REPORT_DIR = Path("reports")
REPORT_DIR.mkdir(exist_ok=True)

# NSL-KDD columns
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

# Load training dataset
df = pd.read_csv(
    DATA_DIR / "KDDTrain+.txt",
    names=columns,
    header=None
)

# Convert labels into binary classes
df["binary_label"] = (
    df["label"].str.lower() != "normal"
).astype(int)

df["traffic_type"] = df["binary_label"].map({
    0: "Normal",
    1: "Attack"
})

sns.set_theme(style="whitegrid")

# 1. Normal vs Attack
plt.figure(figsize=(7, 5))
sns.countplot(data=df, x="traffic_type")
plt.title("Normal vs Attack Traffic")
plt.xlabel("Traffic Type")
plt.ylabel("Number of Records")
plt.tight_layout()
plt.savefig(REPORT_DIR / "traffic_distribution.png")
plt.show()

# 2. Attack category distribution
attack_data = df[df["label"] != "normal"]

plt.figure(figsize=(12, 7))
attack_counts = attack_data["label"].value_counts()
sns.barplot(x=attack_counts.values, y=attack_counts.index)
plt.title("Attack Category Distribution")
plt.xlabel("Number of Records")
plt.ylabel("Attack Category")
plt.tight_layout()
plt.savefig(REPORT_DIR / "attack_categories.png")
plt.show()

# 3. Numerical feature correlation
numeric_df = df.select_dtypes(include="number")
numeric_df = numeric_df.drop(
    columns=["difficulty", "binary_label"],
    errors="ignore"
)

plt.figure(figsize=(16, 12))
sns.heatmap(
    numeric_df.corr(),
    cmap="coolwarm",
    center=0
)
plt.title("Numerical Feature Correlation")
plt.tight_layout()
plt.savefig(REPORT_DIR / "correlation_heatmap.png")
plt.show()

# 4. Dataset information
print("\nDATASET OVERVIEW")
print("----------------------------")
print("Total records:", len(df))
print("Total features:", len(columns) - 2)
print("Normal records:", (df["binary_label"] == 0).sum())
print("Attack records:", (df["binary_label"] == 1).sum())

print("\nNumerical columns:")
print(df.select_dtypes(include="number").columns.tolist())

print("\nCategorical columns:")
print(df.select_dtypes(include="object").columns.tolist())

print("\nEDA completed successfully!")
