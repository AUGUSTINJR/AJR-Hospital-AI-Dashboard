from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.ensemble import RandomForestRegressor
import joblib
import os

def train_los_model(df):

    target = "length_of_stay_days"

    features = [
        'age','gender','BMI','heart_rate','systolic_bp','diastolic_bp',
        'respiratory_rate','temperature','oxygen_saturation',
        'glucose','creatinine','icu_admission',
        'risk_level','high_glucose','high_bp','low_oxygen'
    ]

    X = df[features]
    y = df[target]   

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestRegressor(
        n_estimators=300,
        max_depth=15,
        random_state=42
    )

    model.fit(X_train, y_train)

    preds = model.predict(X_test)

    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5

    print("MAE:", mae)
    print("RMSE:", rmse)

    BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    model_path = os.path.join(BASE_DIR, "models", "los_model1.pkl")

    joblib.dump(model, model_path)
    print("Model saved.")

    return model
