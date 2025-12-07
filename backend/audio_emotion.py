import numpy as np
import torch
from transformers import AutoFeatureExtractor, AutoModelForAudioClassification

class AudioEmotionModel:
    def __init__(self):
        print("Loading Emotion Model (superb/wav2vec2-base-superb-er)…")
        self.model_name = "superb/wav2vec2-base-superb-er"
        
        try:
            self.extractor = AutoFeatureExtractor.from_pretrained(self.model_name)
            self.model = AutoModelForAudioClassification.from_pretrained(self.model_name)
            self.model.eval()
            self.id2label = self.model.config.id2label
        except Exception as e:
            print(f"Warning: Could not load emotion model: {e}")
            print("Falling back to neutral emotion detection")
            self.model = None

    def predict_emotion(self, audio_bytes):
        if self.model is None:
            return "neutral"
            
        try:
            # Convert bytes to float32 array
            audio = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32)
            audio = audio / 32768.0  # Normalize to [-1, 1]
            
            # Check if audio has valid data
            if len(audio) < 1600:  # At least 0.1 seconds at 16kHz
                return "neutral"

            inputs = self.extractor(
                audio,
                sampling_rate=16000,
                return_tensors="pt",
                padding=True,
                max_length=16000 * 10,  # Max 10 seconds
                truncation=True
            )

            with torch.no_grad():
                logits = self.model(**inputs).logits

            emotion_id = torch.argmax(logits, dim=-1).item()
            emotion = self.id2label.get(emotion_id, "neutral")
            return emotion

        except Exception as e:
            print(f"Emotion prediction error: {e}")
            return "neutral"