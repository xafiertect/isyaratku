"""Thread-safe Gesture Stabilizer (debounce) dan Sentence Builder untuk IsyaratKu."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass


@dataclass(frozen=True)
class StabilizerSnapshot:
    """Ringkasan state terkini yang aman dibaca oleh UI Streamlit."""

    current_label: str
    confidence: float
    progress: float  # 0.0 .. 1.0 menuju commit ke kalimat
    sentence: str
    last_committed: str
    fps: float
    latency_ms: float
    hands_detected: int
    model_mode: str


class GestureStabilizer:
    """Menstabilkan prediksi frame-by-frame sebelum masuk ke kalimat.

    Aturan:
    - Prediksi harus bertahan stabil selama `debounce_seconds` dengan confidence >= `min_confidence`.
    - Setelah suatu label masuk ke kalimat, label yang sama tidak akan masuk ulang sampai tangan
      berubah gestur / menghilang atau jeda `repeat_cooldown_seconds` terlewati.
    """

    def __init__(
        self,
        debounce_seconds: float = 1.2,
        min_confidence: float = 0.70,
        repeat_cooldown_seconds: float = 1.5,
    ) -> None:
        self._lock = threading.Lock()
        self.debounce_seconds = debounce_seconds
        self.min_confidence = min_confidence
        self.repeat_cooldown_seconds = repeat_cooldown_seconds

        self._tokens: list[str] = []
        self._candidate_label: str = ""
        self._candidate_since: float = 0.0
        self._last_committed_label: str = ""
        self._last_committed_time: float = 0.0
        self._awaiting_release: bool = False

        self._current_label: str = ""
        self._current_confidence: float = 0.0
        self._current_progress: float = 0.0
        self._fps: float = 0.0
        self._latency_ms: float = 0.0
        self._hands_detected: int = 0
        self._model_mode: str = "Demo Rule-Based"

    def configure(
        self,
        debounce_seconds: float | None = None,
        min_confidence: float | None = None,
        repeat_cooldown_seconds: float | None = None,
    ) -> None:
        with self._lock:
            if debounce_seconds is not None:
                self.debounce_seconds = max(0.2, float(debounce_seconds))
            if min_confidence is not None:
                self.min_confidence = min(0.99, max(0.1, float(min_confidence)))
            if repeat_cooldown_seconds is not None:
                self.repeat_cooldown_seconds = max(0.3, float(repeat_cooldown_seconds))

    def update(
        self,
        label: str | None,
        confidence: float,
        *,
        fps: float = 0.0,
        latency_ms: float = 0.0,
        hands_detected: int = 0,
        model_mode: str = "Demo Rule-Based",
        now: float | None = None,
    ) -> tuple[bool, float]:
        """Perbarui state dengan hasil prediksi frame terbaru.

        Returns:
            (committed, progress)
        """
        ts = time.monotonic() if now is None else now
        committed = False

        with self._lock:
            self._fps = fps
            self._latency_ms = latency_ms
            self._hands_detected = hands_detected
            self._model_mode = model_mode

            if not label or confidence < self.min_confidence:
                self._candidate_label = ""
                self._candidate_since = 0.0
                self._awaiting_release = False
                self._current_label = label or ""
                self._current_confidence = float(confidence)
                self._current_progress = 0.0
                return False, 0.0

            self._current_label = label
            self._current_confidence = float(confidence)

            if label != self._candidate_label:
                self._candidate_label = label
                self._candidate_since = ts
                self._awaiting_release = False
                self._current_progress = 0.0
                return False, 0.0

            # Jika label yang sama baru saja di-commit, tunggu cooldown agar tidak spam
            if self._awaiting_release and label == self._last_committed_label:
                if (ts - self._last_committed_time) < self.repeat_cooldown_seconds:
                    self._current_progress = 1.0
                    return False, 1.0
                # Setelah cooldown selesai, izinkan pengulangan dengan reset timer debounce
                self._awaiting_release = False
                self._candidate_since = ts

            elapsed = ts - self._candidate_since
            progress = min(1.0, elapsed / self.debounce_seconds) if self.debounce_seconds > 0 else 1.0
            self._current_progress = progress

            if elapsed >= self.debounce_seconds:
                self._append_token_locked(label)
                self._last_committed_label = label
                self._last_committed_time = ts
                self._awaiting_release = True
                committed = True

            return committed, progress

    def _append_token_locked(self, token: str) -> None:
        clean = token.strip()
        if not clean:
            return
        # Jika token berupa 1 huruf dan token sebelumnya juga 1 huruf (bukan spasi), gabungkan jadi kata
        if (
            len(clean) == 1
            and self._tokens
            and self._tokens[-1] != " "
            and len(self._tokens[-1]) == 1
        ):
            self._tokens.append(clean)
        elif self._tokens and self._tokens[-1] != " ":
            if len(clean) > 1 or len(self._tokens[-1]) > 1:
                self._tokens.append(" ")
            self._tokens.append(clean)
        else:
            self._tokens.append(clean)

    def _build_sentence_locked(self) -> str:
        return "".join(self._tokens)

    def add_space(self) -> str:
        with self._lock:
            if self._tokens and self._tokens[-1] != " ":
                self._tokens.append(" ")
            return self._build_sentence_locked()

    def backspace(self) -> str:
        with self._lock:
            if self._tokens:
                self._tokens.pop()
            return self._build_sentence_locked()

    def reset(self) -> None:
        with self._lock:
            self._tokens.clear()
            self._candidate_label = ""
            self._candidate_since = 0.0
            self._last_committed_label = ""
            self._awaiting_release = False
            self._current_progress = 0.0

    def append_manual(self, token: str) -> str:
        with self._lock:
            self._append_token_locked(token)
            self._last_committed_label = token.strip()
            return self._build_sentence_locked()

    def get_snapshot(self) -> StabilizerSnapshot:
        with self._lock:
            return StabilizerSnapshot(
                current_label=self._current_label,
                confidence=self._current_confidence,
                progress=self._current_progress,
                sentence=self._build_sentence_locked(),
                last_committed=self._last_committed_label,
                fps=self._fps,
                latency_ms=self._latency_ms,
                hands_detected=self._hands_detected,
                model_mode=self._model_mode,
            )
