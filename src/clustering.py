import pandas as pd
import joblib
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

def run_clustering(df, n_clusters=4):

    features = [
        "age","BMI","heart_rate","systolic_bp",
        "diastolic_bp","glucose","creatinine",
        "oxygen_saturation","respiratory_rate",
        "length_of_stay_days"
    ]

    X = df[features]

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(X_scaled)

    df["patient_cluster"] = clusters

    return df, kmeans, scaler

