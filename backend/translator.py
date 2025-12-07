from transformers import MarianTokenizer, MarianMTModel

class TranslatorModel:
    def __init__(self):
        print("Loading OPUS MT Translator…")
        self.model_name = "Helsinki-NLP/opus-mt-mul-en"
        self.tokenizer = MarianTokenizer.from_pretrained(self.model_name)
        self.model = MarianMTModel.from_pretrained(self.model_name)

    def translate(self, text, tgt="en"):
        inputs = self.tokenizer(text, return_tensors="pt", truncation=True)
        translated = self.model.generate(**inputs)
        return self.tokenizer.decode(translated[0], skip_special_tokens=True)
