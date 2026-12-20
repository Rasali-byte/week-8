"""
Lesson 8 Individual Assignment - PulseCare Health Systems
Replicates:
- Part 1: Load df, Target_Alert encoding, X/y isolation, 80/20 split (random_state=42)
- Task 2: StandardScaler (fit on X_train only, transform X_train & X_test)
- Task 3: LogisticRegression classification + accuracy_score + confusion_matrix
- Task 4: LinearRegression for Systolic Blood Pressure (mmHg) + r2_score + mean_squared_error
"""

from pathlib import Path
import pandas as pd
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    mean_squared_error,
    r2_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

DATASET_PATH = Path("patient_vitals.csv")  # Replace with your downloaded CSV filename

CLASS_FEATURES = [
    "SpO2 Level (%)",
    "Body Temperature (°C)",
    "Systolic Blood Pressure (mmHg)",
    "Diastolic Blood Pressure (mmHg)",
]

REG_FEATURES = [
    "Heart Rate (bpm)",
    "Diastolic Blood Pressure (mmHg)",
    "Body Temperature (°C)",
]
REG_TARGET = "Systolic Blood Pressure (mmHg)"


def main() -> None:
    # Part 1: Load dataset into DataFrame named df
    df = pd.read_csv(DATASET_PATH)

    # Target Encoding: 1 if 'ABNORMAL', 0 if 'NORMAL'
    df["Target_Alert"] = (
        df["Heart Rate Alert"]
        .astype(str)
        .str.strip()
        .str.upper()
        .map({"ABNORMAL": 1, "NORMAL": 0})
    )

    # Isolate Variables (X and y)
    class_df = df.dropna(subset=CLASS_FEATURES + ["Target_Alert"]).copy()
    X = class_df[CLASS_FEATURES]
    y = class_df["Target_Alert"].astype(int)

    # Train/Test Split (80% train, 20% test, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    # Task 2: StandardScaler (fit only on X_train)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Task 3: LogisticRegression Classification
    clf = LogisticRegression(random_state=42)
    clf.fit(X_train_scaled, y_train)
    y_pred_class = clf.predict(X_test_scaled)

    print("Accuracy Score:", accuracy_score(y_test, y_pred_class))
    print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred_class))

    # Task 4: LinearRegression for Systolic Blood Pressure (mmHg)
    reg_df = df.dropna(subset=REG_FEATURES + [REG_TARGET]).copy()
    X_reg = reg_df[REG_FEATURES]
    y_reg = reg_df[REG_TARGET]

    X_reg_train, X_reg_test, y_reg_train, y_reg_test = train_test_split(
        X_reg, y_reg, test_size=0.20, random_state=42
    )

    reg = LinearRegression()
    reg.fit(X_reg_train, y_reg_train)
    y_pred_reg = reg.predict(X_reg_test)

    print("R2 Score:", r2_score(y_reg_test, y_pred_reg))
    print("Mean Squared Error:", mean_squared_error(y_reg_test, y_pred_reg))


if __name__ == "__main__":
    main()