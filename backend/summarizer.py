from transformers import T5Tokenizer, T5ForConditionalGeneration

class Summarizer:
    def __init__(self):
        print("Loading T5 Small Summarizer…")
        self.tokenizer = T5Tokenizer.from_pretrained("t5-small")
        self.model = T5ForConditionalGeneration.from_pretrained("t5-small")

    def summarize(self, text):
        if not text.strip():
            return "No transcript available."
        input_text = "summarize: " + text
        inputs = self.tokenizer.encode(input_text, return_tensors="pt", truncation=True)
        outputs = self.model.generate(inputs, max_length=120, min_length=40)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
