import pandas as pd

def load_data(path):
    df = pd.read_csv(path)

    texts = df["review"].astype(str).tolist()
    labels = df["sentiment"].astype(int).values

    return texts, labels
