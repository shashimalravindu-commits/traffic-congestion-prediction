import joblib
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# 1. Load dataset

df = pd.read_csv("traffic_data.csv")

print("Dataset size:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

# 2. Remove unnecessary spaces from column names

df.columns = df.columns.str.strip()

if "congestion-level" not in df.columns:
    raise ValueError(
        "The column 'congestion-level' was not found."
    )

# 3. Remove missing and duplicate records

df = df.dropna()
df = df.drop_duplicates()

# Remove rows where there are no cars
df = df[df["congestion-level"] != "No cars"]

print("\nDataset size after cleaning:", df.shape)

# 4. Select inputs and target

feature_columns = [
    "number-of-cars",
    "acceleration",
    "deceleration",
    "max-patience"
]

X = df[feature_columns].copy()
y = df["congestion-level"].astype(str).str.strip()

# 5. Convert numerical columns safely

for column in feature_columns:
    X[column] = pd.to_numeric(
        X[column],
        errors="coerce"
    )

valid_rows = X.notna().all(axis=1)

X = X.loc[valid_rows]
y = y.loc[valid_rows]

# 6. Encode target labels

label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)

print("\nCongestion classes:")
print(label_encoder.classes_)

print("\nClass distribution:")
print(y.value_counts())

# 7. Split data

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y_encoded,
    test_size=0.20,
    random_state=42,
    stratify=y_encoded
)

# 8. Train Random Forest

model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    class_weight="balanced"
)

model.fit(X_train, y_train)

# 9. Evaluate model

predictions = model.predict(X_test)

accuracy = accuracy_score(
    y_test,
    predictions
)

print("\nAccuracy:")
print(round(accuracy, 4))

print("\nClassification Report:")
print(
    classification_report(
        y_test,
        predictions,
        target_names=label_encoder.classes_
    )
)

print("\nConfusion Matrix:")
print(
    confusion_matrix(
        y_test,
        predictions
    )
)

# 10. Display feature importance

importance_df = pd.DataFrame({
    "Feature": feature_columns,
    "Importance": model.feature_importances_
}).sort_values(
    by="Importance",
    ascending=False
)

print("\nFeature Importance:")
print(importance_df)

# 11. Save model and label encoder


joblib.dump(
    model,
    "traffic_model.pkl"
)

joblib.dump(
    label_encoder,
    "label_encoder.pkl"
)

joblib.dump(
    feature_columns,
    "feature_columns.pkl"
)

print("\nModel files saved successfully.")