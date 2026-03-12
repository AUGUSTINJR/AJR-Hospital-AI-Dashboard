import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report
from sklearn.preprocessing import StandardScaler
import joblib

FEATURES = [
    "age", "BMI", "heart_rate", "systolic_bp",
    "diastolic_bp", "respiratory_rate", "temperature",
    "oxygen_saturation", "glucose", "creatinine",
    "length_of_stay_days"]

TARGET = "risk_level"

RISK_MAP = {
    0: "Low",
    1: "Medium",
    2: "High"}

def train_classification_models(df):

    X = df[FEATURES]
    y = df[TARGET]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    joblib.dump(scaler, "model/scaler2.pkl" )

    X_train, X_test, y_train, y_test = train_test_split(
        X_scaled,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y)
    
    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=12,
        min_samples_leaf=10,
        class_weight="balanced",
        random_state=42)
    
    model.fit(X_train, y_train)
    preds = model.predict(X_test)
    report = classification_report(y_test, preds)
    print("\nClassification Report:\n")
    print(report)
    return model
