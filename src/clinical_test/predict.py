import torch
import torch.nn.functional as F
from transformers import AutoTokenizer, AutoModelForSequenceClassification

def predict(text):

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(
        "./models/clinical_bert",
        local_files_only=True
    )

    model = AutoModelForSequenceClassification.from_pretrained(
        "./models/clinical_bert",
        local_files_only=True
    )

    model.to(device)
    model.eval()

    id2label = model.config.id2label

    enc = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True
    )

    enc = {k: v.to(device) for k, v in enc.items()}

    with torch.no_grad():
        outputs = model(**enc)

    probs = F.softmax(outputs.logits, dim=1)
    confidence, pred_id = torch.max(probs, dim=1)

    return {
        "label": id2label[pred_id.item()],
        "confidence": round(confidence.item() * 100, 2)
    }
