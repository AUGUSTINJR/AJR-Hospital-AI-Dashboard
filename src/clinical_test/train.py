import torch
from torch.optim import AdamW
from sklearn.model_selection import train_test_split
from tqdm import tqdm

from src.clinical_test.data_loader import load_data
from src.clinical_test.model import get_model

def train_model(data_path, epochs=10, batch_size=4):

    texts, labels, label2id, id2label = load_data(data_path)

    tokenizer, model = get_model(
        num_labels=len(label2id),
        id2label=id2label,
        label2id=label2id
    )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    X_train, X_val, y_train, y_val = train_test_split(
        texts, labels, test_size=0.2, random_state=42
    )

    optimizer = AdamW(model.parameters(), lr=2e-5)

    model.train()

    for epoch in range(epochs):
        total_loss = 0

        for i in range(0, len(X_train), batch_size):
            batch_texts = X_train[i:i+batch_size]
            batch_labels = y_train[i:i+batch_size]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                return_tensors="pt"
            )

            input_ids = enc["input_ids"].to(device)
            attention_mask = enc["attention_mask"].to(device)
            labels_tensor = torch.tensor(batch_labels).to(device)

            outputs = model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels_tensor
            )

            loss = outputs.loss
            total_loss += loss.item()

            loss.backward()
            optimizer.step()
            optimizer.zero_grad()

        print(f"Epoch {epoch+1}/{epochs} Loss: {total_loss/len(X_train)}")

    return model, tokenizer, id2label
