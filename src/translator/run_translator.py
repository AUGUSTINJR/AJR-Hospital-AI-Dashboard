from transformers import MarianMTModel, MarianTokenizer

print("🏥 Doctor–Patient Translator (English ↔ French)")
print("Type 'exit' to stop\n")

print("Loading model (first time only)...")

# English → French
model_en_fr = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
tokenizer_en_fr = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")

# French → English
model_fr_en = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
tokenizer_fr_en = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")


def translate(text, model, tokenizer):
    tokens = tokenizer(text, return_tensors="pt", padding=True)
    output = model.generate(**tokens)
    return tokenizer.decode(output[0], skip_special_tokens=True)


while True:
    text = input("Enter sentence: ")

    if text.lower() == "exit":
        break

    print("\n1  English → French")
    print("2  French → English")

    choice = input("Choice: ")

    if choice == "1":
        result = translate(text, model_en_fr, tokenizer_en_fr)

    elif choice == "2":
        result = translate(text, model_fr_en, tokenizer_fr_en)

    else:
        print("Invalid choice\n")
        continue

    print("\n🩺 Translation:", result)
    print("-" * 40)
