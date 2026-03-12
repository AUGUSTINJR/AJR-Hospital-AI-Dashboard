import torch
from transformers import BertTokenizer, BertForSequenceClassification

MODEL_PATH = "models/sentiment_bert"

# Load once
tokenizer = BertTokenizer.from_pretrained(MODEL_PATH)
model = BertForSequenceClassification.from_pretrained(MODEL_PATH)
model.eval()

def predict_sentiment(text):
    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=64
    )

    with torch.no_grad():
        output = model(**enc)
        pred = torch.argmax(output.logits, dim=1).item()

    return "Positive" if pred == 1 else "Negative"
