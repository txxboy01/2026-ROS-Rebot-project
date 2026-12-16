"""마이크 입력. sounddevice 콜백으로 받은 프레임을 넘겨준다."""
from __future__ import annotations

from typing import Callable

import numpy as np

from .config import AudioConfig


def list_input_devices() -> list[dict]:
    import sounddevice as sd

    return [
        {"index": i, "name": d["name"], "channels": d["max_input_channels"], "default_sr": d["default_samplerate"]}
        for i, d in enumerate(sd.query_devices())
        if d["max_input_channels"] > 0
    ]


# Windows에서 블루투스로 붙은 장치는 "헤드폰(...)"(A2DP)이나 "머리에 거는 수화기(...)"(통화용)로 잡힌다.
# 스피커폰이 USB와 블루투스로 동시에 연결되어 있으면 이름 일부가 둘 다에 맞으므로 USB 쪽을 먼저 고른다.
_BLUETOOTH_MARKERS = ("헤드폰", "headphones", "머리에 거는 수화기", "headset", "hands-free", "bthhfenum")


def pick_device(name: str, devices: list[dict]) -> int | None:
    """이름 일부가 맞는 장치 중 블루투스로 보이지 않는 것을 먼저, 없으면 첫 번째 것을 고른다."""
    matches = [d for d in devices if name.lower() in d["name"].lower()]
    if not matches:
        return None
    for d in matches:
        if not any(m in d["name"].lower() for m in _BLUETOOTH_MARKERS):
            return d["index"]
    return matches[0]["index"]


def resolve_device(device: str | int | None) -> int | None:
    """장치 이름 일부로 번호를 찾는다. 못 찾으면 사용 가능한 장치 목록과 함께 오류."""
    if device is None or isinstance(device, int):
        return device
    if device.isdigit():
        return int(device)
    devices = list_input_devices()
    index = pick_device(device, devices)
    if index is not None:
        return index
    names = ", ".join(f'{d["index"]}:{d["name"]}' for d in devices)
    raise ValueError(f'"{device}" 이름의 마이크가 없습니다. 사용 가능: {names}')


class Microphone:
    def __init__(self, cfg: AudioConfig):
        self.cfg = cfg
        self._stream = None

    def start(self, on_frame: Callable[[np.ndarray], None]) -> None:
        import sounddevice as sd

        def callback(indata, frames, time_info, status):  # noqa: ARG001
            on_frame(indata[:, 0].copy())

        self._stream = sd.InputStream(
            samplerate=self.cfg.sample_rate,
            blocksize=self.cfg.frame_samples,
            channels=1,
            dtype="float32",
            device=resolve_device(self.cfg.device),
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
