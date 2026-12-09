"""Realtime API와 주고받는 소리 변환과, 조각으로 오는 응답 소리를 이어서 재생하는 스피커."""
from __future__ import annotations

import base64
import collections
import threading
import time

import numpy as np

from .config import SAMPLE_RATE


def resample(x: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """선형 보간으로 표본율을 바꾼다. 마이크 16 kHz → 24 kHz(올리기)에 쓰므로 접힘 잡음이 없다."""
    if src_rate == dst_rate or x.size == 0:
        return x.astype(np.float32, copy=False)
    n = int(round(x.size * dst_rate / src_rate))
    pos = np.arange(n) * (src_rate / dst_rate)
    return np.interp(pos, np.arange(x.size), x).astype(np.float32)


def encode_pcm16(samples: np.ndarray) -> str:
    """float32(-1~1) → PCM16 리틀엔디언 → base64 (input_audio_buffer.append 형식)."""
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype("<i2")
    return base64.b64encode(pcm.tobytes()).decode("ascii")


def decode_pcm16(data: str) -> np.ndarray:
    """response.output_audio.delta의 base64 PCM16 → float32."""
    pcm = np.frombuffer(base64.b64decode(data), dtype="<i2")
    return pcm.astype(np.float32) / 32768.0


class StreamPlayer:
    """응답 소리 조각을 받는 대로 이어서 재생한다. 출력 장치는 계속 열어 둔다.

    - feed(): 조각 추가 (바로 돌아옴)
    - clear(): 정지어. 남은 소리를 버려서 다음 블록(20 ms) 안에 조용해진다
    - active: 재생 중이거나, 끝난 지 tail_s가 안 지남. 이 동안 마이크 소리를 서버에 보내지 않는다
    - played_samples: mark() 이후 실제로 스피커로 나간 표본 수 (끊긴 지점을 서버에 알릴 때 씀)
    """

    def __init__(self, device: str | int | None = None, sample_rate: int = SAMPLE_RATE,
                 blocksize: int = 480, tail_s: float = 0.3):
        from app.tts.player import resolve_output_device

        self.device = resolve_output_device(device)
        self.sample_rate = sample_rate
        self.blocksize = blocksize
        self.tail_s = tail_s
        self._chunks: collections.deque[np.ndarray] = collections.deque()
        self._lock = threading.Lock()
        self._played = 0
        self._last_sound = 0.0
        self._stream = None

    def start(self) -> None:
        import sounddevice as sd

        self._stream = sd.OutputStream(samplerate=self.sample_rate, channels=1, dtype="float32",
                                       device=self.device, blocksize=self.blocksize,
                                       callback=self._callback)
        self._stream.start()

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None

    def feed(self, samples: np.ndarray) -> None:
        if samples.size:
            with self._lock:
                self._chunks.append(samples)
                self._last_sound = time.monotonic()

    def clear(self) -> None:
        with self._lock:
            self._chunks.clear()

    def mark(self) -> None:
        with self._lock:
            self._played = 0

    @property
    def played_samples(self) -> int:
        return self._played

    @property
    def active(self) -> bool:
        with self._lock:
            return bool(self._chunks) or time.monotonic() - self._last_sound < self.tail_s

    def _callback(self, outdata, frames, _time, _status) -> None:
        out = outdata[:, 0]
        filled = 0
        with self._lock:
            while filled < frames and self._chunks:
                chunk = self._chunks[0]
                n = min(frames - filled, chunk.size)
                out[filled:filled + n] = chunk[:n]
                filled += n
                if n == chunk.size:
                    self._chunks.popleft()
                else:
                    self._chunks[0] = chunk[n:]
            if filled:
                self._played += filled
                self._last_sound = time.monotonic()
        out[filled:] = 0
