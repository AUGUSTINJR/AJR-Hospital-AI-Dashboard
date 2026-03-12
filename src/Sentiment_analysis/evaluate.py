import torch
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from transformers import BertTokenizer

def evaluate_model(model, texts, labels, batch_size=8):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tokenizer = BertTokenizer.from_pretrained("bert-base-uncased")

    model.eval()
    model.to(device)

    all_preds = []
    all_labels = []

    with torch.no_grad():
        for i in range(0, len(texts), batch_size):
            batch_texts = texts[i:i+batch_size]
            batch_labels = labels[i:i+batch_size]

            enc = tokenizer(
                batch_texts,
                padding=True,
                truncation=True,
                max_length=64,
                return_tensors="pt"
            ).to(device)

            outputs = model(**enc)
            preds = torch.argmax(outputs.logits, dim=1).cpu().numpy()

            all_preds.extend(preds)
            all_labels.extend(batch_labels)

    print("\nConfusion Matrix")
    print(confusion_matrix(all_labels, all_preds))

    print("\nClassification Report")
    print(classification_report(all_labels, all_preds))

    print("Accuracy:", accuracy_score(all_labels, all_preds))
