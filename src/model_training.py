import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import os

# Path to processed dataset
dataset_path = r"C:\Users\aleen\OneDrive\Documents\New folder (2)\Stock\stock_price_prediction\data\processed\AAPL_2023-08-01_2025-08-11_features.csv"

if not os.path.exists(dataset_path):
    raise FileNotFoundError(f"Dataset not found at {dataset_path}")

# Load dataset
df = pd.read_csv(dataset_path)

print("Initial columns:", df.columns.tolist())
print(df.head())

# Choose target column
if "Target" not in df.columns:
    raise ValueError("No 'Target' column found in dataset. Please check preprocessing step.")

y = df["Target"]

# Drop non-numeric columns automatically
X = df.drop(columns=["Target"])
X = X.select_dtypes(include=["number"])  # keep only numeric features

print("Features used for training:", X.columns.tolist())

# Train/test split
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train Random Forest
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Evaluation
print("Accuracy:", accuracy_score(y_test, y_pred))
print(classification_report(y_test, y_pred))

# Save model
model_save_path = r"C:\Users\aleen\OneDrive\Documents\New folder (2)\Stock\stock_price_prediction\models\random_forest.pkl"
os.makedirs(os.path.dirname(model_save_path), exist_ok=True)
joblib.dump(model, model_save_path)

print(f"Model saved to {model_save_path}")
