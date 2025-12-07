import os
import datetime

class AudioStorage:
    def __init__(self, base_dir="records"):
        self.base = base_dir
        os.makedirs(self.base, exist_ok=True)

    def save(self, audio_bytes):
        filename = datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + ".wav"
        path = os.path.join(self.base, filename)
        with open(path, "wb") as f:
            f.write(audio_bytes)
        return path
