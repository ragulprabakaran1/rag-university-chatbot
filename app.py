import streamlit as st
from llmain import rag
from streamlit_mic_recorder import mic_recorder

from gtts import gTTS

import uuid

from speech_to_text import transcribe_audio

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(page_title="College RAG Assistant", page_icon="🎓")

st.title("🎓 College RAG Assistant")
st.write("Ask questions from your PDF documents")

# =========================
# SESSION STATE
# =========================
if "messages" not in st.session_state:
    st.session_state.messages = []

# =========================
# SHOW CHAT HISTORY
# =========================
for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])



# =========================
# VOICE INPUT
# =========================
st.subheader("🎤 Voice Input")

audio = mic_recorder(
    start_prompt="🎤 Start Recording",
    stop_prompt="⏹ Stop Recording"
)

query = None
raw_query = None

# =========================
# PROCESS VOICE
# =========================
if audio:

    if "last_audio" not in st.session_state:
        st.session_state.last_audio = None

    if audio["bytes"] == st.session_state.last_audio:
        st.stop()

    st.session_state.last_audio = audio["bytes"]

    st.write("🎤 Processing voice...")

    try:
        # 🎤 Speech to text
        raw_query = transcribe_audio(audio["bytes"])
        
        if not raw_query:
            st.warning("No speech detected")
            st.stop()

        query = raw_query

        st.success(f"🧑 You said: {raw_query}")

    except Exception as e:
        st.error(f"Voice Error: {e}")
        st.stop()

# =========================
# TEXT INPUT
# =========================
text_query = st.chat_input("💬 Type your question...")

if text_query:
    raw_query = text_query
    query = raw_query

# =========================
# PROCESS QUERY
# =========================
if query and query.strip() != "":

    # Show user message (ORIGINAL INPUT)
    with st.chat_message("user"):
        st.write(raw_query)

    st.session_state.messages.append({
        "role": "user",
        "content": raw_query
    })

    # =========================
    # RAG ANSWER
    # =========================
    answer = rag(query)

    # Show assistant response
    with st.chat_message("assistant"):
        st.write(answer)

    st.session_state.messages.append({
        "role": "assistant",
        "content": answer
    })
    # =========================
    # VOICE OUTPUT
    # =========================

    try:

        # Simple Tamil detection
        tamil_chars = sum('\u0B80' <= c <= '\u0BFF' for c in answer)

        tts_lang = "ta" if tamil_chars > 2 else "en"

        tts = gTTS(
            text=answer,
            lang=tts_lang,
            slow=False
        )

        file_name = f"reply_{uuid.uuid4()}.mp3"

        tts.save(file_name)

        st.audio(file_name)

    except Exception as e:
        st.error(f"TTS Error: {e}")