"""상태 화면 서버 실행기. 브라우저로 http://localhost:8000 을 연다.

    python -m app.web                          화면에서 텍스트로 명령 (마이크 안 씀)
    python -m app.web --voice                  마이크 명령 + 화면 (말이 끝나면 자동 인식)
    python -m app.web --voice --ptt            화면의 마이크 버튼을 누르는 동안만 듣기
    python -m app.web --voice --audio-device PowerConf
    python -m app.web --engine claude          Claude로 해석 (기본 auto: OpenAI 키가 있으면 Realtime)
    python -m app.web --offline --tts off      API 키 없이 화면만 확인

로봇은 기본 MockRobot(가짜 작업대). --robot so101 --follower-port COM4 로 실제 SO-101 을 쓴다.
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser

from app.agent.__main__ import resolve_audio_devices
from app.agent.persona import PERSONAS


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.web", description="상태 화면 서버 (FastAPI + WebSocket)")
    p.add_argument("--host", default="127.0.0.1", help="다른 PC에서 보려면 0.0.0.0")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--open", action="store_true", help="브라우저를 자동으로 연다")
    p.add_argument("--engine", default="auto", choices=["auto", "realtime", "claude"],
                   help="대화 엔진. auto: OPENAI_API_KEY가 있으면 realtime, 없으면 claude")
    p.add_argument("--voice", action="store_true", help="마이크로 명령")
    p.add_argument("--ptt", action="store_true", help="(--voice) 화면의 마이크 버튼을 누르는 동안만 듣기")
    p.add_argument("--device", help="(--voice) 마이크 이름 일부 또는 번호")
    p.add_argument("--speaker-device", help="스피커 이름 일부 또는 번호")
    p.add_argument("--audio-device", help="마이크와 스피커를 같은 장치로 (이름 일부). 기본값은 환경변수 AUDIO_DEVICE")
    p.add_argument("--offline", action="store_true", help="LLM 없이 고정 명령어만")
    p.add_argument("--no-camera", action="store_true", help="카메라 없는 로봇 프로필로 시작")
    p.add_argument("--persona", default="툴메이트", choices=list(PERSONAS))
    p.add_argument("--no-local-stop", action="store_true",
                   help="(realtime) 로컬 Whisper 정지어 감지를 끈다. GPU가 없을 때만. 음성 정지가 느려진다")
    p.add_argument("--model", help="엔진의 모델 이름을 바꾼다")
    p.add_argument("--effort", choices=["low", "medium", "high"], help="생각 깊이 (기본 low)")
    p.add_argument("--tts", default="auto", choices=["auto", "clova", "sapi", "off"], help="음성 안내 엔진")
    p.add_argument("--log", default="logs/events.jsonl", help="이벤트 로그 파일")
    p.add_argument("--step", type=float, default=1.0, help="가짜 로봇의 동작 한 번에 걸리는 초 (화면에서 움직임이 보이게)")
    from app.robot.factory import add_robot_args, make_robot

    add_robot_args(p)
    args = p.parse_args(argv)
    if args.ptt and not args.voice:
        p.error("--ptt는 --voice와 함께 쓴다")

    for stream in (sys.stdout, sys.stderr):   # Windows 한글 깨짐 방지
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")

    try:
        import uvicorn

        from .server import Console, Hub, create_app
    except ImportError as e:
        print(f"서버 패키지가 없습니다 ({e.name}). pip install -r requirements.txt", file=sys.stderr)
        return 1
    from app.tts import load_env_file

    load_env_file()
    from app.realtime.config import RealtimeConfig

    has_key = bool(RealtimeConfig().key())
    if args.engine == "auto":
        args.engine = "realtime" if has_key and not args.offline and not args.ptt else "claude"
    if args.engine == "realtime":
        if args.offline or args.ptt:
            p.error("--offline과 --ptt는 --engine claude에서만 쓴다")
        if not has_key:
            p.error("OPENAI_API_KEY가 없습니다. .env.example을 .env로 복사하고 키를 넣어 주세요")
    try:
        resolve_audio_devices(args)
    except ValueError as e:
        p.error(str(e))

    caps = {"gripper"} if args.no_camera else {"gripper", "vision.top", "vision.front"}
    robot = make_robot(args, caps, step_s=args.step)
    console = Console(args, Hub(), robot=robot)
    url = f"http://{'localhost' if args.host in ('127.0.0.1', '0.0.0.0') else args.host}:{args.port}"
    print(f"상태 화면: {url}   (끝내려면 Ctrl+C)", flush=True)
    print(f"대화 엔진: {console.engine.info()['label']}", flush=True)
    if args.open:
        threading.Timer(1.5, webbrowser.open, args=(url,)).start()
    try:
        uvicorn.run(create_app(console), host=args.host, port=args.port, log_level="warning")
    finally:
        if hasattr(robot, "close"):
            robot.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
