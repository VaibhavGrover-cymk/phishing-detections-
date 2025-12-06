import os
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingClassifier
import pickle

# List of possible dataset files
dataset_files = ["data.csv", "train.csv", "dataset.csv"]

# Find the first dataset file that exists
dataset_path = None
for file in dataset_files:
    if os.path.exists(file):
        dataset_path = file
        break

if dataset_path is None:
    raise FileNotFoundError("No dataset file found.")

print(f"Using dataset: {dataset_path}")

# Load dataset
data = pd.read_csv(dataset_path)

# Replace 'target' with the actual label column in your dataset
label_column = "target"

if label_column not in data.columns:
    raise ValueError(f"Label column '{label_column}' not found.")

# Split features and target
X = data.drop(label_column, axis=1)
y = data[label_column]

# Split into training and test sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train model
gbc = GradientBoostingClassifier()
gbc.fit(X_train, y_train)

# Save new model compatible with Python 3.10 + scikit-learn 1.0.2
with open("model.pkl", "wb") as file:
    pickle.dump(gbc, file)

print("Model trained and saved as 'model.pkl'.")

