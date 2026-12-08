"""목소리 비교용 녹음. 같은 문장을 목소리·모델·말투 지시별로 wav로 저장한다.

    python -m app.realtime.samples                          기본 목소리 전부, 기본 문장
    python -m app.realtime.samples --voices marin cedar --models gpt-realtime-2.1-mini gpt-realtime-2.1
    python -m app.realtime.samples --text "드라이버 드렸습니다."
    python -m app.realtime.samples --no-style               말투 지시 없이 (비교용)

결과는 cache/voice_samples/ 에 <모델>_<목소리>[_nostyle].wav 로 저장된다.
모델이 문장을 그대로 읽게 지시하지만, 가끔 말을 조금 바꿀 수 있다(실제 대화도 같은 모델이 말을 만든다).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

from app.tts import load_env_file
from app.tts.engines import Audio, encode_wav

from .audio import decode_pcm16
from .config import SAMPLE_RATE, RealtimeConfig
from .session import SPEAKING_STYLE
from .transport import RealtimeError, WebSocketTransport

VOICES = ["marin", "cedar", "coral", "sage", "alloy", "ash", "ballad", "echo", "shimmer", "verse"]

DEFAULT_TEXT = "빨간 블록이 두 개 있어요. 왼쪽 것과 오른쪽 것 중에 어느 쪽을 드릴까요? 드라이버는 손잡이가 사용자 쪽으로 가게 건네드렸습니다."

READER = "너는 로봇팔의 목소리다. 사용자가 준 한국어 문장을 한 글자도 바꾸지 않고 그대로 소리 내어 읽는다. 다른 말은 하지 않는다."


def record(cfg: RealtimeConfig, text: str, style: bool) -> np.ndarray:
    ws = WebSocketTransport.open(cfg)
    try:
        pcm = {"type": "audio/pcm", "rate": SAMPLE_RATE}
        instructions = f"{READER}\n\n{SPEAKING_STYLE}" if style else READER
        ws.send({"type": "session.update", "session": {
            "type": "realtime", "instructions": instructions, "output_modalities": ["audio"],
            "audio": {"output": {"format": pcm, "voice": cfg.voice, "speed": cfg.speed}}}})
        ws.send({"type": "conversation.item.create",
                 "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": text}]}})
        ws.send({"type": "response.create"})
        chunks = []
        while True:
            ev = ws.recv()
            if ev is None:
                raise RealtimeError("응답 도중 연결이 끊김")
            kind = ev.get("type")
            if kind == "error":
                raise RealtimeError((ev.get("error") or {}).get("message", "오류"))
            if kind == "response.output_audio.delta":
                chunks.append(decode_pcm16(ev["delta"]))
            elif kind == "response.done":
                break
        return np.concatenate(chunks) if chunks else np.zeros(0, np.float32)
    finally:
        ws.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.realtime.samples", description="목소리 비교용 wav 녹음")
    p.add_argument("--voices", nargs="+", default=VOICES)
    p.add_argument("--models", nargs="+", default=[RealtimeConfig().model])
    p.add_argument("--text", default=DEFAULT_TEXT)
    p.add_argument("--speed", type=float, default=1.0)
    p.add_argument("--no-style", action="store_true", help="말투 지시 없이 녹음")
    p.add_argument("--out", default="cache/voice_samples")
    args = p.parse_args(argv)
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    load_env_file()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    suffix = "_nostyle" if args.no_style else ""
    failed = 0
    for model in args.models:
        for voice in args.voices:
            cfg = RealtimeConfig(model=model, voice=voice, speed=args.speed)
            path = out / f"{model}_{voice}{suffix}.wav"
            try:
                audio = record(cfg, args.text, style=not args.no_style)
            except RealtimeError as e:
                print(f"{path.name}: 실패 - {e}", flush=True)
                failed += 1
                continue
            path.write_bytes(encode_wav(Audio(audio, SAMPLE_RATE)))
            print(f"{path.name}: {audio.size / SAMPLE_RATE:.1f}초", flush=True)
    print(f"저장 위치: {out.resolve()}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
