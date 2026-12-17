"""Text-to-Speech Bahasa Indonesia untuk Streamlit (Web Speech API + fallback gTTS)."""

from __future__ import annotations

import io
import json


def build_web_speech_html(text: str, lang: str = "id-ID", rate: float = 1.0) -> str:
    """Buat snippet HTML/JS ringan untuk membacakan teks via Web Speech API browser."""
    safe_text = json.dumps(text.strip())
    safe_lang = json.dumps(lang)
    safe_rate = max(0.5, min(1.5, float(rate)))

    return f"""
    <script>
      (function() {{
        if (!('speechSynthesis' in window)) {{
          console.warn('Web Speech API tidak didukung di browser ini.');
          return;
        }}
        window.speechSynthesis.cancel();
        const utterance = new SpeechSynthesisUtterance({safe_text});
        utterance.lang = {safe_lang};
        utterance.rate = {safe_rate};
        const voices = window.speechSynthesis.getVoices();
        const idVoice = voices.find(v => v.lang && v.lang.toLowerCase().startsWith('id'));
        if (idVoice) {{
          utterance.voice = idVoice;
        }}
        window.speechSynthesis.speak(utterance);
      }})();
    </script>
    """


def synthesize_gtts_mp3(text: str, lang: str = "id") -> bytes | None:
    """Hasilkan audio MP3 menggunakan gTTS (memerlukan koneksi internet)."""
    clean = text.strip()
    if not clean:
        return None
    try:
        from gtts import gTTS

        buf = io.BytesIO()
        tts = gTTS(text=clean, lang=lang, slow=False)
        tts.write_to_fp(buf)
        buf.seek(0)
        return buf.read()
    except Exception:
        return None
