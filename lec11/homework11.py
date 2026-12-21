import speech_recognition as sr


def transcribe_wavefile(filename, language):
    """Read a WAV file and return speech recognized in the requested language."""
    recognizer = sr.Recognizer()
    with sr.AudioFile(filename) as source:
        audio = recognizer.record(source)

    # Use multilingual Whisper locally; the recording is not sent to an API.
    # Whisper expects a language code such as "en" or "ja", without a region.
    language_code = language.lower().replace("_", "-").split("-", 1)[0]
    return recognizer.recognize_faster_whisper(
        audio,
        model="base",
        init_options={"device": "cpu", "compute_type": "int8"},
        language=language_code,
    ).strip()
