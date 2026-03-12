import numpy as np
import pandas as pd

def prepare_lstm_data(
    csv_path,
    time_steps=48
):
    df = pd.read_csv(csv_path)

    # drop non-feature columns
    drop_cols = ["Time"]
    df = df.drop(columns=drop_cols, errors="ignore")

    # sort per patient
    df = df.sort_values(["patient_id"])

    feature_cols = [
        c for c in df.columns
        if c not in ["patient_id", "label"]
    ]

    X, y = [], []

    for pid, group in df.groupby("patient_id"):
        group = group.reset_index(drop=True)

        # forward fill then zero fill
        group[feature_cols] = (
            group[feature_cols]
            .ffill()
            .fillna(0)
        )

        if len(group) < time_steps:
            continue

        seq = group.iloc[:time_steps][feature_cols].values
        X.append(seq)
        y.append(group["label"].iloc[0])

    return np.array(X), np.array(y)
