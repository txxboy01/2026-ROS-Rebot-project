"""상태 화면 서버 (설계서 5.7).

대화 엔진(engines.py: OpenAI Realtime 또는 Claude)이 내는 이벤트를 브라우저로 보내고, 화면 조작을
받아 넘긴다. 정지 상태는 이 서버가 지킨다: 해제하기 전에는 어떤 엔진도 로봇을 움직이지 못한다.

서버 → 화면 (WebSocket /ws/events, JSON 한 줄씩)
    logs/events.jsonl에 쓰는 이벤트 전부 (stt, llm, tool_call, tool_result, agent_reply,
    persona, estop, tts_start, tts_end, ...) + 화면 전용 이벤트:
    snapshot   연결 직후 한 번. persona, capabilities, objects, layout, robot, engine, estop, state, history
    state      처리 단계. Idle | Listening | Planning | Confirm | Executing | Report | EStop | SelfCheck
    world      작업대 물체 {"objects": [{id, name, kind, color, x, y, slot}]} (mm, x 앞쪽, y 왼쪽)
    joints     집게 목표 위치 {"x_mm", "y_mm", "gripper"(0 닫힘~1 열림), "hold"(쥔 물체 id)}. 도구 인자로 추정한 값
    robot_result  로봇 동작 하나의 결과 {"name", "ok", "message"}
    engine     대화 엔진 상태 {"name", "label", "model", "connected", "offline"}
    speech_start / speech_end   마이크에 말소리가 들어옴 / 끝남
    toolbox, estop_release, selfcheck

화면 → 서버
    {"type": "command", "text": "빨간 블록 줘"}     입력창, 예시, 되묻기 선택지
    {"type": "ptt", "down": true | false}          마이크 버튼 (--ptt일 때만 실제 마이크를 연다)
    {"type": "stop", "source": "screen"}           정지 버튼, Space 두 번
    {"type": "release"}                            정지 해제와 재점검
    {"type": "persona", "name": "집사"}
    {"type": "camera", "top": false}               상단 카메라 분리 흉내 (MockRobot일 때)
    {"type": "reset"}                              작업대 초기화 (MockRobot일 때)
"""
from __future__ import annotations

import asyncio
import copy
import json
import logging
import re
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from app.agent import EventLog, MockRobot, PERSONAS, build_tools
from app.agent.robot import DEFAULT_WORLD

from .engines import ClaudeEngine, GuardedRobot, RealtimeEngine

log = logging.getLogger(__name__)

STATIC = Path(__file__).parent / "static"

# 가상 작업대의 배치 (mm). 실제 로봇은 자세표에서 읽는다 (work_layout)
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
    """대화 엔진 하나와 로봇, 화면을 묶는다. 처리 단계와 정지 상태는 여기서 정한다."""

    def __init__(self, args, hub: Hub, robot=None, realtime_connect=None):
        self.args = args
        self.hub = hub
        self.estopped = False
        self.state = "Idle"
        self._listen_timer: threading.Timer | None = None
        self.events = EventLog(args.log, echo=self._on_logged)
        caps = {"gripper"} if args.no_camera else {"gripper", "vision.top", "vision.front"}
        self.robot = robot if robot is not None else MockRobot(capabilities=caps, step_s=args.step)
        self.is_mock = isinstance(self.robot, MockRobot)
        self.guard = GuardedRobot(self.robot, blocked=lambda: self.estopped, on_result=self._robot_result)
        self.layout = work_layout(self.robot)
        if getattr(args, "engine", "claude") == "realtime":
            self.engine = RealtimeEngine(self, self.guard, connect=realtime_connect)
        else:
            self.engine = ClaudeEngine(self, self.guard)

    @property
    def agent(self):
        return getattr(self.engine, "agent", None)

    # ---- 수명 주기 -----------------------------------------------------------
    def start(self) -> None:
        self.engine.start()

    def close(self) -> None:
        self.engine.close()

    # ---- 엔진과 로봇에서 오는 것 --------------------------------------------------
    def reject(self, stt_event: dict) -> None:
        """비상 정지 중에 들어온 명령. 기록만 남기고 실행하지 않는다."""
        self.events(stt_event)
        self.events({"type": "agent_reply", "status": "rejected", "options": [], "latency_s": 0,
                     "text": "정지 상태입니다. 정지를 해제한 뒤 다시 말씀해 주세요."})

    def speech_start(self) -> None:
        self.hub.publish({"type": "speech_start"})
        if self.state in ("Idle", "Confirm", "Report"):
            self._set_state("Listening")

    def speech_end(self) -> None:
        self.hub.publish({"type": "speech_end"})
        # 잡음으로 판정되어 문장이 안 나오면 듣기 상태에서 빠져나온다
        if self._listen_timer is not None:
            self._listen_timer.cancel()
        self._listen_timer = threading.Timer(3.0, lambda: self.state == "Listening" and self._set_state("Idle"))
        self._listen_timer.daemon = True
        self._listen_timer.start()

    def _robot_result(self, tool: str, out: dict) -> None:
        self.hub.publish({"type": "robot_result", "name": tool, "ok": bool(out.get("ok")),
                          "message": str(out.get("message") or "")})
        if tool in MOTION_TOOLS:
            if not self.estopped:
                self._arm(*self.layout["home"], gripper=1.0)
            self.publish_world()

    def _on_logged(self, e: dict) -> None:
        """EventLog가 파일에 쓴 이벤트를 화면으로 보내고, 처리 단계와 작업대 그림을 따라 바꾼다."""
        self.hub.publish(e)
        typ = e.get("type")
        if typ == "stt":
            # Realtime의 받아쓰기는 도구 호출보다 늦게 올 수 있어 단계를 되돌리지 않는다
            if not e.get("stop_word") and e.get("source") != "realtime":
                self._set_state("Planning")
        elif typ == "listening":
            self._set_state("Listening" if e.get("active") else "Planning")
        elif typ == "tool_call":
            if e.get("name") not in MOTION_TOOLS:
                self._set_state("Planning")
            elif not self.estopped:
                self._set_state("Executing")
                self._aim(e["name"], e.get("args") or {})
        elif typ == "agent_reply":
            self._on_reply_event(e)
        elif typ in ("tts_end", "tts_error"):
            if self.state == "Report":
                self._set_state("Idle")
        elif typ == "llm":
            if e.get("status") in ("failed", "cancelled", "incomplete"):
                if self.state in ("Planning", "Report"):      # 답이 오지 않는다
                    self._set_state("Idle")
            elif self.engine.name == "realtime" and not e.get("calls") and self.state in ("Planning", "Report"):
                self._finish_report()
        elif typ in ("realtime_error", "realtime_disconnected"):
            if self.state in ("Listening", "Planning"):
                self._set_state("Idle")
            self.publish_engine()
        elif typ == "realtime_connected":
            self.publish_engine()
        elif typ == "estop":
            self.estopped = True
            self.guard.insist_stop()
            self._set_state("EStop")
            self.publish_world()

    def _on_reply_event(self, e: dict) -> None:
        status = e.get("status")
        if status == "asked":
            self._set_state("Confirm")
        elif status != "cancelled":
            self._set_state("Report")
            if self.engine.name == "realtime" and self.engine.info()["connected"]:
                return      # "확인해 볼게요" 뒤에 도구 호출이 이어질 수 있다. 응답이 끝나는 llm 이벤트를 기다린다
            if not e.get("text") or not self.engine.speaking:
                self._set_state("Idle")

    def _finish_report(self) -> None:
        if self.engine.speaking:
            threading.Thread(target=self._idle_when_quiet, name="web-quiet", daemon=True).start()
        else:
            self._set_state("Idle")

    def _idle_when_quiet(self) -> None:
        """Realtime 응답은 끝나는 이벤트가 없어 스피커가 조용해질 때를 기다린다."""
        while self.state == "Report" and self.engine.speaking:
            time.sleep(0.1)
        if self.state == "Report":
            self._set_state("Idle")

    # ---- 화면에서 오는 것 -------------------------------------------------------
    async def handle(self, m: dict) -> None:
        typ = m.get("type")
        if typ == "command":
            await asyncio.to_thread(self.command, str(m.get("text") or "")[:300])
        elif typ == "ptt":
            self.ptt(bool(m.get("down")))
        elif typ == "stop":
            await asyncio.to_thread(self.stop, str(m.get("source") or "screen"))
        elif typ == "release":
            await asyncio.to_thread(self.release)
        elif typ == "persona":
            name = str(m.get("name") or "")
            if name in PERSONAS:
                await asyncio.to_thread(self.engine.set_persona, name)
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
        word = STOP_RE.search(text.replace(" ", ""))
        if word:
            self.events({**ScreenText(text).to_event(), "stop_word": word.group()})
            self.stop("screen")
        elif self.estopped:
            self.reject(ScreenText(text).to_event())
        else:
            self.engine.submit(ScreenText(text))

    def ptt(self, down: bool) -> None:
        if not (self.args.ptt and self.args.voice) or self.estopped:
            return
        self.engine.ptt(down)
        if down:
            self._set_state("Listening")

    def stop(self, source: str = "screen") -> None:
        self.engine.stop(source)

    def release(self) -> None:
        """정지 해제. 진행 중이던 동작이 끝났고 점검이 통과해야 풀린다."""
        if not self.estopped:
            return
        self._show_state("SelfCheck")
        if not self.guard.wait_done(3.0):
            result = {"ok": False, "error": "아직 멈추는 중입니다. 잠시 뒤 다시 눌러 주세요."}
        else:
            check = getattr(self.robot, "self_check", None)    # 실제 로봇 모듈이 제공하면 쓴다
            result = check() if callable(check) else {"ok": True, "joints": 6}
        if result.get("ok"):
            self.estopped = False
            self.events({"type": "estop_release"})
        self.events({"type": "selfcheck", **result, "capabilities": sorted(self.robot.capabilities)})
        self._show_state("EStop" if self.estopped else "Idle")

    def set_camera(self, top: bool) -> None:
        """카메라 분리 흉내. 실제 로봇에 없는 능력을 화면에서 켤 수는 없다."""
        if not self.is_mock:
            return
        caps = set(self.robot.capabilities)
        (caps.add if top else caps.discard)("vision.top")
        self.robot.capabilities = caps
        self.engine.refresh_tools()
        self.events({"type": "toolbox", "capabilities": sorted(caps), "tools": self._tool_names()})

    def reset_world(self) -> None:
        if not self.is_mock or self.guard.busy:
            return
        self.robot.objects = {o.id: o for o in copy.deepcopy(DEFAULT_WORLD)}
        self.engine.refresh_tools()
        self._arm(*self.layout["home"], gripper=1.0)
        self.publish_world()

    # ---- 화면 상태 --------------------------------------------------------------
    def _tool_names(self) -> list[str]:
        return [t.name for t in build_tools(self.robot.capabilities)]

    def snapshot(self, history: list[dict]) -> dict:
        return {"type": "snapshot", "t": _now(), "persona": self.engine.persona, "personas": list(PERSONAS),
                "capabilities": sorted(self.robot.capabilities), "tools": self._tool_names(),
                "objects": self.world(), "layout": self.layout, "robot": self.robot_info(),
                "engine": self.engine.info(), "estop": self.estopped, "state": self.state,
                "ptt": bool(self.args.ptt and self.args.voice), "voice": bool(self.args.voice), "history": history}

    def robot_info(self) -> dict:
        if self.is_mock:
            return {"mock": True, "label": "가상 작업대", "port": None}
        cfg = getattr(self.robot, "cfg", None)
        return {"mock": False, "label": "SO-101", "port": getattr(cfg, "follower_port", None)}

    def world(self) -> list[dict]:
        """작업대 물체. 로봇 모듈이 world()를 주면 그대로 쓰고, MockRobot이면 칸 위치를 계산해 그린다."""
        own = getattr(self.robot, "world", None)
        if callable(own):
            return own()
        objects = getattr(self.robot, "objects", None)
        if not isinstance(objects, dict):
            return []
        slots = self.layout["slots"]
        out, fill = [], {}
        for o in list(objects.values()):
            x, y = o.x_mm, o.y_mm
            if o.slot in slots:
                n = fill.get(o.slot, 0)
                fill[o.slot] = n + 1
                (sx, sy), (dx, dy) = slots[o.slot], SLOT_OFF[n % len(SLOT_OFF)]
                x, y = sx + dx, sy + dy
            out.append({"id": o.id, "name": o.name, "kind": o.kind, "color": o.color, "x": x, "y": y, "slot": o.slot})
        return out

    def publish_world(self) -> None:
        try:
            self.hub.publish({"type": "world", "objects": self.world()})
        except RuntimeError:        # 명령 처리 스레드가 물체 목록을 바꾸는 중이면 다음 기회에
            pass

    def publish_engine(self) -> None:
        # 만드는 도중(__init__)에 온 이벤트면 아직 엔진이 없다
        if getattr(self, "engine", None) is not None:
            self.hub.publish({"type": "engine", **self.engine.info()})

    def _set_state(self, s: str) -> None:
        if (self.estopped and s != "EStop") or s == self.state:
            return
        self._show_state(s)

    def _show_state(self, s: str) -> None:
        self.state = s
        self.hub.publish({"type": "state", "state": s})

    def _arm(self, x: float, y: float, gripper: float = 1.0, hold: str | None = None) -> None:
        self.hub.publish({"type": "joints", "x_mm": x, "y_mm": y, "gripper": gripper, "hold": hold})

    def _aim(self, name: str, args: dict) -> None:
        """도구 인자로 집게가 갈 곳을 짐작해 화면에 보낸다. 로봇 모듈이 실제 관절값을 주면 그걸로 바꾼다."""
        slots, pad, home = self.layout["slots"], self.layout["pad"], self.layout["home"]
        m = re.search(r"([1-9])번칸", str(args.get("place") or "").replace(" ", ""))
        dest = slots.get(f"{m.group(1)}번 칸") if m else None
        start, hold = None, None
        if name in ("pick_and_place", "hand_over", "push"):
            target = next((o for o in self.world() if o["id"] == args.get("target_id")), None)
            if target is not None:
                start, hold = (target["x"], target["y"]), target["id"]
            if name == "hand_over":
                dest = pad
        elif name == "pick_from_slot":
            start = slots.get(f"{args.get('slot')}번 칸")
            dest = dest or pad
        if start is not None:
            self._arm(*start, gripper=1.0)
            if name != "push":
                self._arm(*start, gripper=0.0, hold=hold)
                if dest is not None:
                    self._arm(*dest, gripper=0.0, hold=hold)
                    self._arm(*dest, gripper=1.0)
        elif name == "tidy_up":
            for slot in slots.values():
                self._arm(*slot, gripper=0.5)
        elif name == "gesture":
            for dy in (0, 60, -60, 0):
                self._arm(230, dy, 1.0)
        elif name == "go_home":
            self._arm(*home, gripper=1.0)


def work_layout(robot) -> dict:
    """칸, 건네기 패드, 대기 위치 (mm). 실제 로봇이면 자세표에서 읽어 실제 배치대로 그린다."""
    default = {"slots": dict(SLOT_MM), "pad": PAD_MM, "home": HOME_MM}
    poses, arm = getattr(robot, "poses", None), getattr(robot, "arm", None)
    if poses is None or arm is None:
        return default
    try:
        from app.robot.poses import joints

        def tip(frame) -> tuple[float, float]:
            p = arm.kin.pose(joints(frame))
            return round(p["x"], 1), round(p["y"], 1)

        def at(s) -> tuple[float, float]:
            return (s.xyz[0], s.xyz[1]) if s.xyz else tip(s.grasp)

        return {"slots": {f"{n}번 칸": at(s) for n, s in sorted(poses.slots.items())},
                "pad": at(poses.handover), "home": tip(poses.home)}
    except Exception:  # noqa: BLE001 - 그림 때문에 실행이 막히면 안 된다
        log.exception("자세표에서 배치를 읽지 못해 기본 배치로 그립니다")
        return default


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

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.middleware("http")
    async def no_cache(request, call_next):
        response = await call_next(request)
        if not request.url.path.startswith("/static/fonts/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html")

    @app.websocket("/ws/events")
    async def ws_events(ws: WebSocket):
        # 다른 웹사이트가 이 PC의 로봇을 조작하지 못하게, 이 서버가 준 화면만 받는다
        origin = ws.headers.get("origin")
        if origin and urlsplit(origin).netloc != ws.headers.get("host"):
            await ws.close(code=1008)
            return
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
