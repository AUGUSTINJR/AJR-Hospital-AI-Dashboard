from sklearn.preprocessing import StandardScaler
import joblib
import os

def create_los_features(df, training=True):

    df = df.copy()

    # Encode categorical
    df['gender'] = df['gender'].map({'Male': 1, 'Female': 0})
    df['risk_level'] = df['risk_level'].map({'Low': 0, 'Medium': 1, 'High': 2})

    # Clinical flags
    df['high_glucose'] = (df['glucose'] > 140).astype(int)
    df['high_bp'] = (df['systolic_bp'] > 140).astype(int)
    df['low_oxygen'] = (df['oxygen_saturation'] < 92).astype(int)

    num_cols = [
        'age','BMI','heart_rate','systolic_bp','diastolic_bp',
        'respiratory_rate','temperature','oxygen_saturation',
        'glucose','creatinine'
    ]

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scaler_path = os.path.join(BASE_DIR, "models", "los_scaler1.pkl")

    if training:
        scaler = StandardScaler()
        df[num_cols] = scaler.fit_transform(df[num_cols])
        joblib.dump(scaler, scaler_path)
        print("Scaler saved.")
    else:
        scaler = joblib.load(scaler_path)
        df[num_cols] = scaler.transform(df[num_cols])

    return df
