import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.utils import class_weight

from src.LSTM.lstm_data import prepare_lstm_data
from src.LSTM.lstm_model import build_lstm_model


def train_lstm(data_path, epochs=10, batch_size=32):
    X, y = prepare_lstm_data(data_path)

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    # ---- CLASS WEIGHTS ----
    weights = class_weight.compute_class_weight(
        class_weight="balanced",
        classes=np.unique(y_train),
        y=y_train
    )

    class_weights = {0: weights[0], 1: weights[1]}
    print("Class weights:", class_weights)

    timesteps = X.shape[1]
    features = X.shape[2]

    model = build_lstm_model(timesteps, features)

    model.fit(
        X_train,
        y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        class_weight=class_weights
    )

    # model.save("model/lstm_icu_model.keras")
    return model
