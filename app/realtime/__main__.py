"""OpenAI Realtime 음성 대화 실행기. 기본은 가짜 작업대(MockRobot), --robot so101 이면 실제 로봇.

    python -m app.realtime                         말로 명령하고 말로 답을 듣는다
    python -m app.realtime --text                  키보드로 명령, 글자로 답 (마이크·스피커 없이 개발)
    python -m app.realtime --audio-device PowerConf    스피커폰 하나로 마이크+스피커
    python -m app.realtime --no-local-stop         로컬 Whisper 정지어 감지 끄기 (GPU 없을 때. 정지가 느려짐)

OPENAI_API_KEY는 환경변수나 저장소 최상위 .env 파일에 넣는다 (.env.example 참고).
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time

from app.agent.__main__ import resolve_audio_devices
from app.agent.events import EventLog
from app.agent.persona import PERSONAS
from app.agent.robot import MockRobot

from .config import RealtimeConfig
from .session import RealtimeSession

_TAGS = {"asked": "질문", "cancelled": "정지", "offline": "오프라인", "error": "오류", "rejected": "다시"}


def make_echo(quiet: bool):
    def echo(e: dict) -> None:
        kind = e["type"]
        if kind == "agent_reply":
            if e.get("text"):
                print(f"[{_TAGS.get(e['status'], '로봇')}] {e['text']}", flush=True)
                for i, o in enumerate(e.get("options") or [], 1):
                    print(f"   {i}) {o}", flush=True)
        elif kind == "stt":
            tag = "정지어" if e.get("stop_word") else "들음"
            print(f"[{tag}] {e['text']}" + ("" if e.get("source") == "realtime" else "  (로컬)"), flush=True)
        elif kind == "estop":
            pass   # agent_reply(cancelled)로 이미 표시된다
        elif kind == "realtime_connected":
            print(f"   · 연결됨 ({e['model']})", flush=True)
        elif kind == "realtime_disconnected":
            print("   · 연결 끊김. 다시 연결하는 동안은 고정 명령어만 알아듣습니다", flush=True)
        elif quiet:
            return
        elif kind == "tool_call":
            print(f"   → {e['name']}({', '.join(f'{k}={v}' for k, v in e['args'].items())})", flush=True)
        elif kind == "tool_result":
            msg = e.get("message") or ", ".join(
                f"{o['id']} {o['name']}({o['position']})" for o in e.get("objects", [])) or "없음"
            print(f"   ← {'성공' if e.get('ok') else '실패'}: {msg}", flush=True)
        elif kind == "first_output":
            print(f"   · 첫 응답까지 {e['latency_s']}s", flush=True)
        elif kind == "persona":
            print(f"   · 페르소나: {e['name']}", flush=True)
        elif kind == "realtime_error":
            print(f"   · 오류: {e.get('error')}", flush=True)
    return echo


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="python -m app.realtime", description="OpenAI Realtime 음성 대화 → 로봇 도구 호출")
    p.add_argument("--text", action="store_true", help="키보드로 명령, 글자로 답")
    p.add_argument("--model", help="Realtime 모델 (기본 gpt-realtime-2.1-mini)")
    p.add_argument("--voice", help="목소리 (기본 marin. cedar, alloy, ash, ballad, coral, echo, sage, shimmer, verse)")
    p.add_argument("--persona", default="툴메이트", choices=list(PERSONAS))
    p.add_argument("--no-camera", action="store_true", help="카메라 없는 로봇 프로필로 실행")
    p.add_argument("--no-local-stop", action="store_true", help="로컬 Whisper 정지어 감지를 끈다 (GPU 없을 때)")
    p.add_argument("--device", help="마이크 이름 일부 또는 번호")
    p.add_argument("--speaker-device", help="스피커 이름 일부 또는 번호")
    p.add_argument("--audio-device", help="마이크와 스피커를 같은 장치로 (이름 일부). 기본값은 환경변수 AUDIO_DEVICE")
    p.add_argument("--log", default="logs/events.jsonl", help="이벤트 로그 파일")
    p.add_argument("-q", "--quiet", action="store_true", help="도구 호출 과정은 숨기고 답만 표시")
    from app.robot.factory import add_robot_args, make_robot

    add_robot_args(p)
    args = p.parse_args(argv)

    for stream in (sys.stdin, sys.stdout, sys.stderr):   # Windows 한글 깨짐 방지
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(message)s")
    from app.tts import load_env_file

    load_env_file()
    try:
        resolve_audio_devices(args)
    except ValueError as e:
        p.error(str(e))

    cfg = RealtimeConfig(persona=args.persona)
    if args.model:
        cfg.model = args.model
    if args.voice:
        cfg.voice = args.voice
    if not cfg.key():
        print("OPENAI_API_KEY가 없습니다. .env.example을 .env로 복사하고 키를 넣어 주세요.", file=sys.stderr)
        return 2

    events = EventLog(args.log, echo=make_echo(args.quiet))
    caps = {"gripper"} if args.no_camera else {"gripper", "vision.top", "vision.front"}
    robot = make_robot(args, caps)
    print(f"{'가짜 작업대' if isinstance(robot, MockRobot) else '로봇'} ({'카메라 없음' if 'vision.top' not in robot.capabilities else '카메라 있음'}):\n{robot.describe()}")
    print("칸: 1번 칸, 2번 칸, 3번 칸\n")

    try:
        if args.text:
            return run_text(robot, cfg, events)
        return run_voice(robot, cfg, events, args)
    finally:
        if hasattr(robot, "close"):
            robot.close()


def _connect_or_explain(session: RealtimeSession) -> bool:
    print("Realtime 서버에 연결하는 중...", flush=True)
    if session.wait_connected(timeout=15):
        return True
    reason = session.fatal_error or "시간 초과"
    print(f"연결하지 못했습니다: {reason}\n고정 명령어 모드로 동작합니다.", flush=True)
    return False


def run_text(robot: MockRobot, cfg: RealtimeConfig, events: EventLog) -> int:
    session = RealtimeSession(robot, cfg, on_event=events, text_mode=True)
    with session:
        _connect_or_explain(session)
        print("명령을 입력하세요. /world /stop /quit")
        while True:
            try:
                line = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                return 0
            if not line:
                continue
            if line == "/quit":
                return 0
            if line == "/world":
                print(robot.describe())
                continue
            if line == "/stop":
                session.stop("keyboard")
                continue
            session.send_text(line)
            if not session.wait_idle(timeout=60):
                print("   · 응답이 60초 넘게 없습니다", flush=True)


def run_voice(robot: MockRobot, cfg: RealtimeConfig, events: EventLog, args) -> int:
    from app.audio import VoiceConfig, VoiceListener
    from app.audio.mic import Microphone
    from app.tts import TTSConfig, build_speaker

    from .audio import StreamPlayer

    player = StreamPlayer(args.speaker_device, tail_s=cfg.tail_s)
    # 고정 문구("멈췄습니다." 등)와 연결이 끊겼을 때의 답은 Windows 음성으로 로컬에서 말한다
    notice = build_speaker(TTSConfig(engine="sapi", device=args.speaker_device), on_event=events)
    session = RealtimeSession(robot, cfg, on_event=events, player=player, notice=notice)

    vcfg = VoiceConfig()
    if args.device:
        vcfg.audio.device = args.device
    mic = Microphone(vcfg.audio)
    listener = None
    if args.no_local_stop:
        print("로컬 정지어 감지를 끕니다. 정지어는 서버 인식으로만 잡혀서 1초 이상 늦을 수 있습니다.", flush=True)
    else:
        print("정지어 감지용 음성 인식 모델 불러오는 중...", flush=True)
        listener = VoiceListener(on_transcript=session.on_local_transcript, on_stop=session.on_local_stop,
                                 cfg=vcfg, mic=_TeeMic(mic, session.feed_audio))
        if notice is not None:
            notice.on_mute = listener.set_muted

    if notice is not None:
        notice.start()
        # 첫 "멈췄습니다."가 늦지 않게 미리 만들어 캐시에 넣는다 (Windows 음성은 문장마다 약 1초)
        threading.Thread(target=notice.prewarm, kwargs={"personas": [cfg.persona]}, daemon=True).start()
    player.start()
    try:
        with session:
            _connect_or_explain(session)
            if listener is not None:
                listener.start()
            else:
                mic.start(session.feed_audio)
            print("준비됨. 말하면 명령으로 처리합니다. 끝내려면 Ctrl+C.", flush=True)
            try:
                while True:
                    time.sleep(0.5)
            except KeyboardInterrupt:
                pass
            finally:
                if listener is not None:
                    listener.close()
                else:
                    mic.stop()
    finally:
        player.close()
        if notice is not None:
            notice.close()
    return 0


class _TeeMic:
    """마이크 하나를 로컬 정지어 감지(VoiceListener)와 Realtime 세션이 같이 쓴다."""

    def __init__(self, mic, also):
        self.mic = mic
        self.also = also

    def start(self, on_frame) -> None:
        def both(frame):
            on_frame(frame)
            self.also(frame, self.mic.cfg.sample_rate)
        self.mic.start(both)

    def stop(self) -> None:
        self.mic.stop()


if __name__ == "__main__":
    raise SystemExit(main())
