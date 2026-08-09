from faster_whisper import WhisperModel
from pydub import AudioSegment
import tempfile
import sounddevice as sd
from scipy.io.wavfile import write

model = WhisperModel(
    "small",
    compute_type="int8"
)

def listen():

    fs = 16000
    seconds = 7

    print("\n🎤 Speak now...")

    recording = sd.rec(
        int(seconds * fs),
        samplerate=fs,
        channels=1
    )

    sd.wait()

    temp_wav = "temp_voice.wav"

    write(temp_wav, fs, recording)

    segments, info = model.transcribe(
        temp_wav,
        beam_size=5,
        vad_filter=True
    )

    query = ""

    for segment in segments:
        query += segment.text

    print("Detected language:", info.language)
    print("🧑 You:", query)

    return query.strip()


"""import speech_recognition as sr
import pyttsx3

#from llmain import rag   # 🔥 IMPORTANT FIX
from llmain import rag_english

from multilingual import detect_language

# 🔊 Text to Speech
engine = pyttsx3.init()

def speak(text, lang="en"):
    print("\n🤖:", text)

    voices = engine.getProperty('voices')

    # Tamil voice if available
    if lang == "ta":
        for voice in voices:
            if "tamil" in voice.name.lower():
                engine.setProperty('voice', voice.id)
                break

    engine.say(text)
    engine.runAndWait() 

'''def speak(text):
    print("\n🤖:", text)
    engine.say(text)
    engine.runAndWait()'''


'''def listen():
    recognizer = sr.Recognizer()

    try:
        with sr.Microphone() as source:
            print("\n🎤 Speak now (or say 'exit')...")
            recognizer.adjust_for_ambient_noise(source)

            audio = recognizer.listen(source, timeout=5, phrase_time_limit=5)

        #query = recognizer.recognize_google(audio)
        query = recognizer.recognize_google(audio, language="en-US")
        print("🧑 You:", query)
        return query

    except sr.WaitTimeoutError:
        print("⏳ No speech detected")
        return ""

    except Exception as e:
        print("❌ Error:", e)
        return ""
'''
# LOOP
'''while True:
    query = listen()

    if query.strip() == "":
        continue

    if "exit" in query.lower():
        speak("Goodbye!")
        break

    answer = rag(query)   # ✅ now works
    speak(answer)'''
while True:
    print("\nChoose input mode:")
    print("1. 🎤 Voice")
    print("2. ⌨️ Text")
    print("3. ❌ Exit")

    choice = input("Enter choice (1/2/3): ")

    if choice == "1":
        query = listen()

    elif choice == "2":
        query = input("🧑 You: ")

    elif choice == "3":
        speak("Goodbye!")
        break

    else:
        print("Invalid choice")
        continue

    if query.strip() == "":
        continue

    #answer = rag(query)
    '''answer = rag_english(query)
    speak(answer)'''
    
    lang = detect_language(query)
    answer = rag(query)
    speak(answer, lang)"""