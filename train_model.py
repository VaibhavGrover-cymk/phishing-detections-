import pandas as pd
from sklearn.ensemble import RandomForestClassifier
import joblib
import os

print("Loading dataset...")
data = pd.read_csv("phishing.csv")  # CSV must be in the same folder

TARGET_COLUMN = "class"  # <-- your actual target column

if TARGET_COLUMN not in data.columns:
    raise Exception(f"Dataset error: '{TARGET_COLUMN}' column not found. Fix your CSV first.")

X = data.drop(TARGET_COLUMN, axis=1)
y = data[TARGET_COLUMN]

print("Training model...")
model = RandomForestClassifier()
model.fit(X, y)

if not os.path.exists("pickle"):
    os.makedirs("pickle")

joblib.dump(model, "pickle/phishing_model.pkl")
print("Model trained and saved successfully!")
