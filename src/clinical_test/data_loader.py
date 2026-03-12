import pandas as pd

def load_data(path):
    df = pd.read_csv(path)

    texts = df["note"].astype(str).tolist()

    # Convert label names → numbers
    label_names = sorted(df["label"].unique())
    label2id = {l: i for i, l in enumerate(label_names)}
    id2label = {i: l for l, i in label2id.items()}

    labels = df["label"].map(label2id).values

    return texts, labels, label2id, id2label
