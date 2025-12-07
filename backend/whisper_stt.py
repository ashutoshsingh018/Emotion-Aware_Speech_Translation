import numpy as np
import torch
from transformers import WhisperProcessor, WhisperForConditionalGeneration

class WhisperTranscriber:
    def __init__(self):
        print("Loading Whisper Tiny (CPU)…")
        self.processor = WhisperProcessor.from_pretrained("openai/whisper-tiny")
        self.model = WhisperForConditionalGeneration.from_pretrained("openai/whisper-tiny")
        self.model.eval()

    def transcribe_chunk(self, audio_bytes):
        try:
            # Convert bytes to numpy array
            audio_np = np.frombuffer(audio_bytes, dtype=np.int16).astype(np.float32) / 32768.0
            
            # Whisper expects 16kHz audio
            inputs = self.processor(
                audio_np, 
                sampling_rate=16000, 
                return_tensors="pt"
            )
            
            with torch.no_grad():
                predicted_ids = self.model.generate(
                    inputs["input_features"],
                    max_length=448,
                    num_beams=1,
                    do_sample=False
                )
            
            transcription = self.processor.decode(predicted_ids[0], skip_special_tokens=True)
            return transcription.strip()
            
        except Exception as e:
            print(f"Whisper transcription error: {e}")
            return ""