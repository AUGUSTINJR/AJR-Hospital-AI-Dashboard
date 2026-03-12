from transformers import AutoTokenizer, AutoModelForSequenceClassification

def get_model(num_labels, id2label, label2id):
    model_name = "prajjwal1/bert-tiny"

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id
    )

    return tokenizer, model
