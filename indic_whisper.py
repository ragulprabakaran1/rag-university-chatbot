from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
import torch
import tempfile
import os

MODEL_NAME = "ai4bharat/indicwhisper-small"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Loading IndicWhisper model...")

model = AutoModelForSpeechSeq2Seq.from_pretrained(
    MODEL_NAME,
    torch_dtype=torch.float32
)

model.to(device)

processor = AutoProcessor.from_pretrained(MODEL_NAME)

pipe = pipeline(
    "automatic-speech-recognition",
    model=model,
    tokenizer=processor.tokenizer,
    feature_extractor=processor.feature_extractor,
    chunk_length_s=30,
    device=0 if device == "cuda" else -1,
)

print("IndicWhisper loaded successfully")


def transcribe_audio(audio_bytes):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(audio_bytes)
        temp_audio_path = temp_audio.name

    result = pipe(temp_audio_path)

    os.remove(temp_audio_path)

    return result["text"]