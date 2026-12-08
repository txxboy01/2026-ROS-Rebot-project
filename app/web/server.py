"""상태 화면 서버 (설계서 5.7).

명령 모듈(CommandAgent, VoiceCommandRunner)과 음성 입출력은 지금과 똑같이 돌고, 이 서버는
그 이벤트를 브라우저로 보내고 화면 조작을 받아 넘기기만 한다.

서버 → 화면 (WebSocket /ws/events, JSON 한 줄씩)
    logs/events.jsonl에 쓰는 이벤트 전부 (stt, llm, tool_call, tool_result, agent_reply,
    persona, estop, tts_start, tts_end, ...) + 화면 전용 이벤트:
    snapshot   연결 직후 한 번. persona, capabilities, objects, estop, state, history(최근 이벤트)
    state      처리 단계. Idle | Listening | Planning | Confirm | Executing | Report | EStop | SelfCheck
    world      작업대 물체 {"objects": [{id, name, kind, color, x, y, slot}]} (mm, x 앞쪽, y 왼쪽)
    joints     집게 목표 위치 {"x_mm", "y_mm", "gripper"(0 닫힘~1 열림)}. 지금은 도구 인자로 추정한 값
    speech_start / speech_end   마이크에 말소리가 들어옴 / 끝남
    toolbox, estop_release, selfcheck

화면 → 서버
    {"type": "command", "text": "빨간 블록 줘"}     입력창, 예시, 되묻기 선택지
    {"type": "ptt", "down": true | false}          마이크 버튼 (--ptt일 때만 실제 마이크를 연다)
    {"type": "stop", "source": "screen"}           정지 버튼, Space 두 번
    {"type": "release"}                            정지 해제와 재점검
    {"type": "persona", "name": "집사"}
    {"type": "camera", "top": false}               상단 카메라 분리 흉내 (능력 변경)
    {"type": "reset"}                              작업대 초기화 (MockRobot일 때)
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import threading
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from app.agent import AgentConfig, CommandAgent, EventLog, MockRobot, PERSONAS, VoiceCommandRunner, build_tools
from app.agent.robot import DEFAULT_WORLD

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"

# 화면에 그릴 위치 (mm). 상태 화면(index.html)의 SLOTS, PAD, HOME과 같은 값
SLOT_MM = {"1번 칸": (296, 120), "2번 칸": (296, 0), "3번 칸": (296, -120)}
SLOT_OFF = [(0, 0), (0, 32), (0, -32), (-12, 16), (-12, -16)]
PAD_MM = (120, -176)
HOME_MM = (150, 0)
MOTION_TOOLS = {"pick_and_place", "tidy_up", "hand_over", "pick_from_slot", "push", "gesture", "go_home"}

# 입력창에 쓴 정지어도 LLM을 거치지 않고 바로 멈춘다 (app/audio의 stt.stop_words와 같은 말)
STOP_RE = re.compile("멈춰|정지|스톱|그만")
NO_HISTORY = {"state", "world", "joints", "speech_start", "speech_end"}


def _now() -> str:
    return datetime.now().isoformat(timespec="milliseconds")


@dataclass
class ScreenText:
    """화면 입력창 문장. VoiceCommandRunner가 음성 Transcript와 똑같이 다룰 수 있게 맞춘 모양."""
    text: str
    confidence: float = 1.0

    def to_event(self) -> dict:
        return {"type": "stt", "text": self.text, "confidence": self.confidence, "source": "screen"}


class Hub:
    """여러 스레드(음성 입력, 명령 처리, 음성 안내)에서 오는 이벤트를 연결된 화면 전부에 보낸다."""

    def __init__(self, keep: int = 300):
        self.loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._queues: set[asyncio.Queue] = set()
        self._history: deque[dict] = deque(maxlen=keep)

    def publish(self, event: dict) -> None:
        """아무 스레드에서나 불러도 된다."""
        if "t" not in event:
            event = {"t": _now(), **event}
        text = json.dumps(event, ensure_ascii=False, default=str)
        with self._lock:
            if event.get("type") not in NO_HISTORY:
                self._history.append(event)
            queues = list(self._queues)
        loop = self.loop
        if loop is None or loop.is_closed():
            return
        for q in queues:
            loop.call_soon_threadsafe(q.put_nowait, text)

    def subscribe(self) -> tuple[asyncio.Queue, list[dict]]:
        """새 화면 등록. 등록 시점까지의 기록과 그 뒤의 이벤트가 겹치거나 빠지지 않게 같이 돌려준다."""
        q: asyncio.Queue = asyncio.Queue()
        with self._lock:
            self._queues.add(q)
            return q, list(self._history)

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._queues.discard(q)


class Console:
    """명령 모듈 한 벌과 화면을 묶는다. `python -m app.agent`의 run_voice와 같은 연결에 화면을 더한 것."""

    def __init__(self, args, hub: Hub, robot=None):
        from app.agent.__main__ import make_speaker

        self.args = args
        self.hub = hub
        self.events = EventLog(args.log, echo=self._on_logged)
        cfg = AgentConfig(offline=args.offline, persona=args.persona)
        if args.model:
            cfg.model = args.model
        if args.effort:
            cfg.effort = args.effort
        caps = {"gripper"} if args.no_camera else {"gripper", "vision.top", "vision.front"}
        self.robot = robot if robot is not None else MockRobot(capabilities=caps, step_s=args.step)
        self.agent = CommandAgent(self.robot, cfg, on_event=self.events)
        self.speaker = make_speaker(args, self.events)
        self.runner = VoiceCommandRunner(self.agent, on_reply=self._on_reply, on_event=self.events,
                                         interrupt=self.speaker.stop if self.speaker is not None else None)
        self.listener = None
        self.estopped = False
        self.state = "Idle"
        self._listen_timer: threading.Timer | None = None

    # ---- 수명 주기 -----------------------------------------------------------
    def start(self) -> None:
        self.runner.start()
        if self.args.voice:
            self._start_voice()

    def close(self) -> None:
        if self.listener is not None:
            self.listener.close()
        self.runner.close()
        if self.speaker is not None:
            self.speaker.close()

    def _start_voice(self) -> None:
        from app.audio import VoiceConfig, VoiceListener

        vcfg = VoiceConfig()
        if self.args.device:
            vcfg.audio.device = self.args.device
        print("음성 인식 모델 불러오는 중...", flush=True)
        self.listener = VoiceListener(on_transcript=self._heard, on_stop=self.runner.on_stop, cfg=vcfg,
                                      push_to_talk=self.args.ptt,
                                      on_speech_start=self._speech_start, on_speech_end=self._speech_end)
        if self.speaker is not None:
            # 로봇이 말하는 동안은 명령을 받지 않는다 (정지어는 계속 듣는다)
            self.speaker.on_mute = self.listener.set_muted
        self.listener.start()
        print("마이크 준비됨", flush=True)

    # ---- 명령 모듈에서 오는 것 --------------------------------------------------
    def _heard(self, t) -> None:
        if self.estopped:
            self.events(t.to_event())
            self._reject_estopped()
            return
        self.runner.on_transcript(t)

    def _speech_start(self) -> None:
        self.hub.publish({"type": "speech_start"})
        if self.state in ("Idle", "Confirm", "Report"):
            self._set_state("Listening")

    def _speech_end(self) -> None:
        self.hub.publish({"type": "speech_end"})
        # 잡음으로 판정되어 문장이 안 나오면 듣기 상태에서 빠져나온다
        if self._listen_timer is not None:
            self._listen_timer.cancel()
        self._listen_timer = threading.Timer(3.0, lambda: self.state == "Listening" and self._set_state("Idle"))
        self._listen_timer.daemon = True
        self._listen_timer.start()

    def _on_reply(self, r) -> None:
        from app.agent.__main__ import speak

        speak(self.speaker, self.agent, r)

    def _on_logged(self, e: dict) -> None:
        """EventLog가 파일에 쓴 이벤트를 화면으로 보내고, 처리 단계와 작업대 그림을 따라 바꾼다."""
        self.hub.publish(e)
        typ = e.get("type")
        if typ == "stt":
            if not e.get("stop_word") and not self.estopped:
                self._set_state("Planning")
        elif typ == "tool_call":
            if e.get("name") in MOTION_TOOLS:
                self._set_state("Executing")
                self._aim(e["name"], e.get("args") or {})
        elif typ == "tool_result":
            if e.get("name") in MOTION_TOOLS:
                self._arm(*HOME_MM, gripper=1.0)
            self.publish_world()
        elif typ == "agent_reply":
            # 고정 명령어 모드는 tool_result를 남기지 않으므로 답이 나올 때 한 번 더 맞춘다
            if e.get("tools"):
                self._arm(*HOME_MM, gripper=1.0)
                self.publish_world()
            status = e.get("status")
            if status == "asked":
                self._set_state("Confirm")
            elif status != "cancelled":
                self._set_state("Report")
                if self.speaker is None or not e.get("text"):
                    self._set_state("Idle")
        elif typ in ("tts_end", "tts_error"):
            if self.state == "Report":
                self._set_state("Idle")
        elif typ == "estop":
            self.estopped = True
            self._set_state("EStop")
            self.publish_world()
        elif typ == "persona" or typ == "toolbox":
            pass

    # ---- 화면에서 오는 것 -------------------------------------------------------
    async def handle(self, m: dict) -> None:
        typ = m.get("type")
        if typ == "command":
            self.command(str(m.get("text") or "")[:300])
        elif typ == "ptt":
            self.ptt(bool(m.get("down")), str(m.get("text") or ""))
        elif typ == "stop":
            self.stop(str(m.get("source") or "screen"))
        elif typ == "release":
            await asyncio.to_thread(self.release)
        elif typ == "persona":
            name = str(m.get("name") or "")
            if name in PERSONAS:
                await asyncio.to_thread(self.agent.set_persona, name)
        elif typ == "camera":
            await asyncio.to_thread(self.set_camera, bool(m.get("top")))
        elif typ == "reset":
            await asyncio.to_thread(self.reset_world)
        else:
            log.warning("모르는 화면 메시지: %s", m)

    def command(self, text: str) -> None:
        text = text.strip()
        if not text:
            return
        if STOP_RE.search(text.replace(" ", "")):
            self.events({**ScreenText(text).to_event(), "stop_word": STOP_RE.search(text.replace(" ", "")).group()})
            self.stop("screen")
            return
        if self.estopped:
            self.events(ScreenText(text).to_event())
            self._reject_estopped()
            return
        self.runner.on_transcript(ScreenText(text))

    def ptt(self, down: bool, text: str = "") -> None:
        if self.listener is not None and self.args.ptt:
            if self.estopped:
                return
            if down:
                self.listener.begin_utterance()
                self._set_state("Listening")
            else:
                self.listener.end_utterance()
        elif not down and text:
            # 마이크를 안 쓰는 모드에서는 입력창 문장을 말한 것으로 처리
            self.command(text)

    def stop(self, source: str = "screen") -> None:
        self.runner.stop(source=source)

    def release(self) -> None:
        if not self.estopped:
            return
        self.estopped = False
        self.events({"type": "estop_release"})
        self._set_state("SelfCheck")
        check = getattr(self.robot, "self_check", None)    # 실제 로봇 모듈이 제공하면 쓴다
        result = check() if callable(check) else {"ok": True, "joints": 6}
        self.events({"type": "selfcheck", **result, "capabilities": sorted(self.robot.capabilities)})
        self._arm(*HOME_MM, gripper=1.0)
        self._set_state("Idle")

    def set_camera(self, top: bool) -> None:
        caps = set(self.robot.capabilities)
        if top:
            caps.add("vision.top")
        else:
            caps.discard("vision.top")
        self.robot.capabilities = caps
        self.agent.new_session()       # 도구 목록이 바뀌므로 대화를 새로 시작
        self.events({"type": "toolbox", "capabilities": sorted(caps),
                     "tools": [t.name for t in build_tools(caps)]})

    def reset_world(self) -> None:
        if isinstance(self.robot, MockRobot):
            self.robot.objects = {o.id: o for o in copy.deepcopy(DEFAULT_WORLD)}
        self.agent.new_session()
        self._arm(*HOME_MM, gripper=1.0)
        self.publish_world()

    # ---- 화면 상태 --------------------------------------------------------------
    def snapshot(self, history: list[dict]) -> dict:
        return {"type": "snapshot", "t": _now(), "persona": self.agent.persona,
                "capabilities": sorted(self.robot.capabilities), "objects": self.world(),
                "estop": self.estopped, "state": self.state, "ptt": bool(self.args.ptt and self.args.voice),
                "voice": bool(self.args.voice), "history": history}

    def world(self) -> list[dict]:
        """작업대 물체. 로봇 모듈이 world()를 주면 그대로 쓰고, MockRobot이면 칸 위치를 계산해 그린다."""
        own = getattr(self.robot, "world", None)
        if callable(own):
            return own()
        objects = getattr(self.robot, "objects", None)
        if not isinstance(objects, dict):
            return []
        out, fill = [], {}
        for o in list(objects.values()):
            x, y = o.x_mm, o.y_mm
            if o.slot in SLOT_MM:
                n = fill.get(o.slot, 0)
                fill[o.slot] = n + 1
                (sx, sy), (dx, dy) = SLOT_MM[o.slot], SLOT_OFF[n % len(SLOT_OFF)]
                x, y = sx + dx, sy + dy
            out.append({"id": o.id, "name": o.name, "kind": o.kind, "color": o.color, "x": x, "y": y, "slot": o.slot})
        return out

    def publish_world(self) -> None:
        try:
            self.hub.publish({"type": "world", "objects": self.world()})
        except RuntimeError:        # 명령 처리 스레드가 물체 목록을 바꾸는 중이면 다음 기회에
            pass

    def _set_state(self, s: str) -> None:
        if self.estopped and s != "EStop":
            return
        if s == self.state:
            return
        self.state = s
        self.hub.publish({"type": "state", "state": s})

    def _reject_estopped(self) -> None:
        self.events({"type": "agent_reply", "status": "rejected", "options": [], "latency_s": 0,
                     "text": "비상 정지 중이에요. 정지를 해제한 뒤 다시 말씀해 주세요."})

    def _arm(self, x: float, y: float, gripper: float = 1.0) -> None:
        self.hub.publish({"type": "joints", "x_mm": x, "y_mm": y, "gripper": gripper})

    def _aim(self, name: str, args: dict) -> None:
        """도구 인자로 집게가 갈 곳을 짐작해 화면에 보낸다. 로봇 모듈이 실제 관절값을 주면 그걸로 바꾼다."""
        objs = {o["id"]: o for o in self.world()}
        target = objs.get(args.get("target_id"))
        if target is not None:
            self._arm(target["x"], target["y"], 1.0)
            self._arm(target["x"], target["y"], 0.0)
            if name == "hand_over":
                self._arm(*PAD_MM, gripper=0.0)
            elif name == "pick_and_place" and args.get("place") in SLOT_MM:
                self._arm(*SLOT_MM[args["place"]], gripper=0.0)
        elif name == "pick_from_slot":
            self._arm(*SLOT_MM.get(f"{args.get('slot')}번 칸", HOME_MM), gripper=0.0)
            self._arm(*PAD_MM, gripper=0.0)
        elif name == "tidy_up":
            for slot in SLOT_MM.values():
                self._arm(*slot, gripper=0.5)
        elif name == "gesture":
            self._arm(230, 0, 1.0)
            self._arm(230, 60, 1.0)
            self._arm(230, -60, 1.0)
        elif name == "go_home":
            self._arm(*HOME_MM, gripper=1.0)


def create_app(console: Console) -> FastAPI:
    hub = console.hub

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        hub.loop = asyncio.get_running_loop()
        await asyncio.to_thread(console.start)
        try:
            yield
        finally:
            await asyncio.to_thread(console.close)

    app = FastAPI(title="SO-101 상태 화면", lifespan=lifespan)

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        await ws.accept()
        q, history = hub.subscribe()

        async def pump():
            while True:
                await ws.send_text(await q.get())

        sender = None
        try:
            # 스냅숏을 먼저 보내고, 그 사이에 쌓인 이벤트는 그 뒤에 이어서 보낸다
            await ws.send_text(json.dumps(console.snapshot(history), ensure_ascii=False, default=str))
            sender = asyncio.create_task(pump())
            while True:
                raw = await ws.receive_text()
                try:
                    m = json.loads(raw)
                except json.JSONDecodeError:
                    continue
                if isinstance(m, dict):
                    await console.handle(m)
        except WebSocketDisconnect:
            pass
        finally:
            if sender is not None:
                sender.cancel()
            hub.unsubscribe(q)

    return app
