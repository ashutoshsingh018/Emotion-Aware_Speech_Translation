from fastapi import FastAPI, WebSocket
from fastapi.middleware.cors import CORSMiddleware
from starlette.websockets import WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from whisper_stt import WhisperTranscriber
from translator import TranslatorModel
from sentiment_engine import SentimentEngine
from audio_emotion import AudioEmotionModel
from summarizer import Summarizer
from recommender import AgentRecommender

app = FastAPI()

# CORS for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize all models once at startup
print("🚀 Initializing models...")
whisper_model = WhisperTranscriber()
translator_model = TranslatorModel()
sentiment_model = SentimentEngine()
emotion_model = AudioEmotionModel()
summarizer_model = Summarizer()
recommender_model = AgentRecommender()
print("✅ All models loaded successfully!")


@app.get("/")
async def root():
    return {"status": "Emotion Analyzer API Running"}


@app.websocket("/stream")
async def stream_audio(websocket: WebSocket):
    await websocket.accept()
    print("✅ Client connected")

    audio_buffer = bytearray()
    full_transcript = ""
    sentiment_timeline = []

    try:
        while True:
            # Receive raw PCM audio from frontend
            chunk = await websocket.receive_bytes()
            audio_buffer.extend(chunk)

            # Process approx 0.5 sec audio (16kHz * 2 bytes * 0.5s = 16000 bytes)
            if len(audio_buffer) < 16000:
                continue

            pcm_bytes = bytes(audio_buffer)
            audio_buffer.clear()

            # ---- SPEECH TO TEXT ----
            try:
                text = whisper_model.transcribe_chunk(pcm_bytes)
                if not text or not text.strip():
                    continue
            except Exception as e:
                print(f"❌ Whisper error: {e}")
                continue

            # ---- TRANSLATION ----
            try:
                translation = translator_model.translate(text)
            except Exception as e:
                print(f"❌ Translation error: {e}")
                translation = text  # Fallback to original text

            # ---- SENTIMENT ----
            try:
                sentiment = sentiment_model.score(text)
                sentiment_timeline.append(sentiment)
            except Exception as e:
                print(f"❌ Sentiment error: {e}")
                sentiment = 0.0

            # ---- EMOTION (AUDIO MODEL) ----
            try:
                emotion = emotion_model.predict_emotion(pcm_bytes)
            except Exception as e:
                print(f"❌ Emotion error: {e}")
                emotion = "neutral"

            # Append to full transcript
            full_transcript += text + " "

            # ---- SEND STREAMING UPDATE ----
            await websocket.send_json({
                "transcript": text,
                "translation": translation,
                "sentiment": sentiment,
                "emotion": emotion,
            })

    except WebSocketDisconnect:
        print("🔌 Client disconnected - generating summary...")
    except Exception as e:
        print(f"❌ Stream fatal error: {e}")

    # ---- GENERATE FINAL SUMMARY ----
    try:
        if full_transcript.strip():
            summary = summarizer_model.summarize(full_transcript)
            suggestion = recommender_model.suggest(summary)

            await websocket.send_json({
                "summary": summary,
                "agent_suggestion": suggestion,
                "sentiment_timeline": sentiment_timeline,
            })
            print("✅ Summary sent to client")
    except Exception as e:
        print(f"❌ Summary generation error: {e}")

    # Close connection gracefully
    try:
        await websocket.close()
    except Exception:
        pass


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)