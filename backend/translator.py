from transformers import MarianMTModel, MarianTokenizer

# Load once
model_en_fr = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-en-fr")
tokenizer_en_fr = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-en-fr")

model_fr_en = MarianMTModel.from_pretrained("Helsinki-NLP/opus-mt-fr-en")
tokenizer_fr_en = MarianTokenizer.from_pretrained("Helsinki-NLP/opus-mt-fr-en")


def translate_text(text, direction):
    
    if direction == "en-fr":
        tokens = tokenizer_en_fr(text, return_tensors="pt", padding=True)
        output = model_en_fr.generate(**tokens)
        return tokenizer_en_fr.decode(output[0], skip_special_tokens=True)

    elif direction == "fr-en":
        tokens = tokenizer_fr_en(text, return_tensors="pt", padding=True)
        output = model_fr_en.generate(**tokens)
        return tokenizer_fr_en.decode(output[0], skip_special_tokens=True)

    else:
        return "Invalid direction"
