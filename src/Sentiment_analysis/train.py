import torch
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer, BertForSequenceClassification
from torch.optim import AdamW
from src.Sentiment_analysis.data_loader import load_data

def train_model(data_path, epochs=1, batch_size=4):
    texts, labels = load_data(data_path)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, stratify=labels, random_state=42
    )

    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")
    model = BertForSequenceClassification.from_pretrained(
        "bert-base-uncased", num_labels=2
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    optimizer = AdamW(model.parameters(), lr=2e-5)
    model.train()

    for epoch in range(epochs):
        print(f"\nEpoch {epoch+1}/{epochs}")

        for i in range(0, len(X_train), batch_size):
            batch_texts = X_train[i:i+batch_size]
            batch_labels = torch.tensor(
                y_train[i:i+batch_size], dtype=torch.long
            ).to(device)

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(device)

            output = model(**enc, labels=batch_labels)
            loss = output.loss

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        print("Loss:", loss.item())

    return model,tokenizer