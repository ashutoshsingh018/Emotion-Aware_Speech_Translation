from transformers import AutoTokenizer, AutoModelForSeq2SeqLM

class AgentRecommender:
    def __init__(self):
        print("Loading FLAN-T5 Small…")
        self.tokenizer = AutoTokenizer.from_pretrained("google/flan-t5-small")
        self.model = AutoModelForSeq2SeqLM.from_pretrained("google/flan-t5-small")

    def suggest(self, summary):
        prompt = f"Customer summary: {summary}\n\nSuggest 3 helpful actions:"
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True)
        outputs = self.model.generate(inputs["input_ids"], max_length=80)
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)
