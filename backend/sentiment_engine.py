import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification

class SentimentEngine:
    def __init__(self):
        print("Loading DistilBERT SST-2 Sentiment…")
        self.tokenizer = AutoTokenizer.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")
        self.model = AutoModelForSequenceClassification.from_pretrained("distilbert-base-uncased-finetuned-sst-2-english")

    def score(self, text):
        inputs = self.tokenizer(text, return_tensors="pt")
        logits = self.model(**inputs).logits
        probs = logits.softmax(dim=1).squeeze()
        positive = probs[1].item()
        negative = probs[0].item()
        return round((positive - negative) * 100, 2)
