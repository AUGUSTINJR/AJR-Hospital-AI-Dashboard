import torch
import pandas as pd
from sklearn.metrics import classification_report
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from src.clinical_test.data_loader import load_data

def evaluate(data_path):

    texts, labels, label2id, id2label = load_data(data_path)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained("./models/clinical_bert", local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained("./models/clinical_bert", local_files_only=True)

    model.to(device)
    model.eval()

    preds = []

    for text in texts:
        enc = tokenizer(text, return_tensors="pt", truncation=True, padding=True)
        enc = {k: v.to(device) for k, v in enc.items()}

        with torch.no_grad():
            outputs = model(**enc)

        pred = torch.argmax(outputs.logits, dim=1).item()
        preds.append(pred)

    print(classification_report(labels, preds, target_names=list(label2id.keys())))
