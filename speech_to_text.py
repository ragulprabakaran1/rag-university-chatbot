from faster_whisper import WhisperModel
import tempfile
import os

print("Loading Whisper model...")

model = WhisperModel(
    "medium",
    compute_type="int8"
)

print("Whisper loaded successfully")


def transcribe_audio(audio_bytes):

    with tempfile.NamedTemporaryFile(delete=False, suffix=".wav") as temp_audio:
        temp_audio.write(audio_bytes)
        temp_audio_path = temp_audio.name

    segments, info = model.transcribe(
        temp_audio_path,
        beam_size=5,
        vad_filter=True
    )

    query = ""

    for segment in segments:
        query += segment.text

    os.remove(temp_audio_path)

    print("Detected language:", info.language)

    return query.strip()