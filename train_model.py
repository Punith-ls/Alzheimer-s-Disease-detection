import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# Load your dataset
df = pd.read_csv("alzheimers_disease_data.csv")

# Clean and prepare
df_cleaned = df.drop(columns=["PatientID", "DoctorInCharge"])

# Select only Age and MMSE as features for training to match app.py
X = df_cleaned[["Age", "MMSE"]]
y = df_cleaned["Diagnosis"]

# Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Split data
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# Train model
model = RandomForestClassifier(random_state=42)
model.fit(X_train, y_train)

# Save model and scaler as .pkl
joblib.dump(model, "model.pkl")
joblib.dump(scaler, "scaler.pkl")

print("✅ Model and Scaler saved as .pkl files")
