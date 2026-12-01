"""음성 안내 시험 도구.

    python -m app.tts "안녕하세요. 툴메이트입니다."             기본 페르소나 목소리로 말하기
    python -m app.tts --persona "겁 많은 고양이" "여기요…"
    python -m app.tts --all "드라이버 드렸습니다."             페르소나 목소리 전부 차례로
    python -m app.tts --speaker nminsang --speed -1 "문장"     화자 직접 지정 (목소리 고르기용)
    python -m app.tts --engine sapi "문장"                    Windows 기본 음성
    python -m app.tts --save out.wav "문장"                   재생 대신 파일로 저장
    python -m app.tts --prewarm                               고정 문구 미리 합성해 캐시에 저장
    python -m app.tts --devices                               스피커 목록
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

from .config import TTSConfig, load_env_file
from .engines import ClovaEngine, SapiEngine, TTSError, encode_wav
from .player import SoundDevicePlayer, list_output_devices
from .speaker import FIXED_PHRASES, Speaker
from .text import clean
from .voices import PERSONA_VOICES, Voice, voice_for


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.tts", description="문장을 음성으로")
    p.add_argument("text", nargs="?", help="말할 문장")
    p.add_argument("--engine", default="auto", choices=["auto", "clova", "sapi"])
    p.add_argument("--persona", default="툴메이트", choices=list(PERSONA_VOICES))
    p.add_argument("--all", action="store_true", help="모든 페르소나 목소리로 차례로")
    p.add_argument("--speaker", help="클로바 화자 ID 직접 지정 (예: nara, vdonghyun)")
    p.add_argument("--speed", type=int, default=0, help="(--speaker) -5 빠름 ~ 10 느림")
    p.add_argument("--pitch", type=int, default=0, help="(--speaker) -5 높게 ~ 5 낮게")
    p.add_argument("--device", help="스피커 이름 일부 또는 번호")
    p.add_argument("--save", help="재생하지 않고 wav 파일로 저장")
    p.add_argument("--no-cache", action="store_true", help="캐시를 쓰지 않고 매번 합성")
    p.add_argument("--prewarm", action="store_true", help="고정 문구를 페르소나별로 미리 합성")
    p.add_argument("--devices", action="store_true", help="스피커 목록")
    args = p.parse_args(argv)

    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    load_env_file()

    if args.devices:
        for d in list_output_devices():
            print(f'{d["index"]:>3}  {d["name"]}')
        return 0

    cfg = TTSConfig(device=args.device)
    try:
        engine = _engine(args.engine, cfg)
    except TTSError as e:
        print(f"오류: {e}", file=sys.stderr)
        return 1
    print(f"엔진: {engine.name}")

    if args.prewarm:
        speaker = Speaker(engine, None, player=_NoPlayer(), cfg=cfg)
        n = speaker.prewarm(FIXED_PHRASES)
        print(f"{n}개 문장을 {cfg.cache_dir}/{engine.name}에 저장했습니다.")
        return 0

    if not args.text:
        p.error("말할 문장을 주세요")
    text = clean(args.text)

    if args.speaker:
        voices = [(args.speaker, Voice(args.speaker, speed=args.speed, pitch=args.pitch))]
    elif args.all:
        voices = [(name, voice_for(name)) for name in PERSONA_VOICES]
    else:
        voices = [(args.persona, voice_for(args.persona))]

    for label, voice in voices:
        t0 = time.monotonic()
        try:
            audio = engine.synthesize(text, voice) if args.no_cache or args.save else \
                Speaker(engine, None, _NoPlayer(), cfg)._cached(engine, text, voice)
        except TTSError as e:
            print(f"[{label}] 실패: {e}", file=sys.stderr)
            return 1
        print(f"[{label}] {voice.speaker}  합성 {time.monotonic() - t0:.2f}s, 길이 {audio.duration_s:.1f}s")
        if args.save:
            path = Path(args.save)
            if len(voices) > 1:
                path = path.with_name(f"{path.stem}_{voice.speaker}{path.suffix}")
            if path.exists():
                print(f"이미 있는 파일이라 저장하지 않음: {path}", file=sys.stderr)
                return 1
            path.write_bytes(encode_wav(audio))
            print(f"  → {path}")
        else:
            SoundDevicePlayer(cfg.device).play(audio)
    return 0


def _engine(choice: str, cfg: TTSConfig):
    if choice == "clova" or (choice == "auto" and cfg.credentials() is not None):
        return ClovaEngine(cfg)
    return SapiEngine(cfg.sample_rate)


class _NoPlayer:
    def play(self, audio) -> bool:
        return True

    def stop(self) -> None:
        pass


if __name__ == "__main__":
    raise SystemExit(main())
