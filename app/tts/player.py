"""스피커 재생. 재생 중 stop()을 부르면 다음 블록(약 20 ms) 안에 끊긴다."""
from __future__ import annotations

import threading
from typing import Protocol

from .engines import Audio


class Player(Protocol):
    def play(self, audio: Audio) -> bool:
        """끝까지 재생하면 True, stop()으로 끊기면 False. 재생이 끝날 때까지 블록."""
        ...

    def stop(self) -> None: ...


def list_output_devices() -> list[dict]:
    import sounddevice as sd

    return [
        {"index": i, "name": d["name"], "channels": d["max_output_channels"]}
        for i, d in enumerate(sd.query_devices())
        if d["max_output_channels"] > 0
    ]


def resolve_output_device(device: str | int | None) -> int | None:
    if device is None or isinstance(device, int):
        return device
    if device.isdigit():
        return int(device)
    from app.audio.mic import pick_device

    devices = list_output_devices()
    index = pick_device(device, devices)
    if index is not None:
        return index
    names = ", ".join(f'{d["index"]}:{d["name"]}' for d in devices)
    raise ValueError(f'"{device}" 이름의 스피커가 없습니다. 사용 가능: {names}')


class SoundDevicePlayer:
    def __init__(self, device: str | int | None = None, blocksize: int = 480):
        self.device = resolve_output_device(device)
        self.blocksize = blocksize
        self._stopped = threading.Event()

    def play(self, audio: Audio) -> bool:
        import sounddevice as sd

        self._stopped.clear()
        data = audio.samples
        pos = 0
        done = threading.Event()

        def callback(outdata, frames, _time, _status):
            nonlocal pos
            if self._stopped.is_set():
                outdata.fill(0)
                raise sd.CallbackStop
            chunk = data[pos:pos + frames]
            outdata[:len(chunk), 0] = chunk
            outdata[len(chunk):] = 0
            pos += frames
            if len(chunk) < frames:
                raise sd.CallbackStop

        with sd.OutputStream(samplerate=audio.sample_rate, channels=1, dtype="float32",
                             device=self.device, blocksize=self.blocksize,
                             callback=callback, finished_callback=done.set):
            # 끝나거나 끊길 때까지. 오디오 장치가 멈춰도 영원히 기다리지 않게 상한을 둔다
            done.wait(timeout=audio.duration_s + 5.0)
        return not self._stopped.is_set()

    def stop(self) -> None:
        self._stopped.set()
