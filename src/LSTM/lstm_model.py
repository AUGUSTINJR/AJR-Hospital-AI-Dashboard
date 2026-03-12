from keras.models import Sequential
from keras.layers import LSTM, Dense, Input, Dropout, Bidirectional

def build_lstm_model(timesteps, features):
    model = Sequential([
        Input(shape=(timesteps, features)),

        Bidirectional(LSTM(64, return_sequences=True)),
        Dropout(0.3),

        LSTM(32),
        Dense(1, activation="sigmoid")
    ])

    model.compile(
        optimizer="adam",
        loss="binary_crossentropy",
        metrics=["accuracy"]
    )

    return model

