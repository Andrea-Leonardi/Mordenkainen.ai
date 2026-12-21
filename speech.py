"""On-device speech-to-text for short campaign messages."""
from io import BytesIO
import os
import threading

_lock = threading.Lock()
_model = None
MAX_AUDIO_BYTES = 8 * 1024 * 1024
MAX_AUDIO_SECONDS = 90


def transcribe(payload, language=None):
    global _model
    try:
        from faster_whisper import WhisperModel
        from faster_whisper.audio import decode_audio
    except ImportError as error:
        raise RuntimeError("Whisper is unavailable. Install requirements-voice.txt.") from error

    try:
        samples = decode_audio(BytesIO(payload), sampling_rate=16000)
    except Exception as error:
        raise ValueError("This audio format could not be decoded.") from error
    if not len(samples) or len(samples) > MAX_AUDIO_SECONDS * 16000:
        raise ValueError("Use a recording between 1 and 90 seconds.")

    with _lock:
        try:
            if _model is None:
                _model = WhisperModel(os.getenv("WHISPER_MODEL", "base"), device="cpu",
                                      compute_type="int8", cpu_threads=4)
            segments, _ = _model.transcribe(samples, language=language, beam_size=3,
                                             vad_filter=True, condition_on_previous_text=False)
            text = " ".join(segment.text.strip() for segment in segments if segment.text.strip())
        except Exception as error:
            raise RuntimeError("Local transcription failed. Check the Whisper installation and model.") from error
    return text
