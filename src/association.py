import pandas as pd
from mlxtend.frequent_patterns import apriori, association_rules

def run_association(df):

    basket = pd.DataFrame()

    # Clinical Conditions (Based on Medical Thresholds)

    # High Blood Pressure
    basket["high_bp"] = (
        (df["systolic_bp"] > 140) | 
        (df["diastolic_bp"] > 90)
    ).astype(int)

    # Low Oxygen
    basket["low_oxygen"] = (df["oxygen_saturation"] < 92).astype(int)

    # High Glucose
    basket["high_glucose"] = (df["glucose"] > 180).astype(int)

    # High Heart Rate
    basket["high_heart_rate"] = (df["heart_rate"] > 100).astype(int)

    # Kidney Issue Indicator
    basket["high_creatinine"] = (df["creatinine"] > 1.3).astype(int)

    # Long Hospital Stay
    basket["long_stay"] = (
        df["length_of_stay_days"] > df["length_of_stay_days"].median()
    ).astype(int)

    # Cluster Binary (If Exists)
    if "patient_cluster" in df.columns:
        for c in sorted(df["patient_cluster"].unique()):
            basket[f"cluster_{c}"] = (df["patient_cluster"] == c).astype(int)

    # Run Apriori
    freq = apriori(basket, min_support=0.05, use_colnames=True)

    rules = association_rules(freq, metric="confidence", min_threshold=0.6)

    rules = rules.sort_values("lift", ascending=False)

    return rules
