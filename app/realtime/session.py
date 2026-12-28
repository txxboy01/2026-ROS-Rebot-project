"""OpenAI Realtime 음성 대화: 듣기 → 판단(도구 호출) → 로봇 → 말하기를 세션 하나로.

    마이크 ─┬─ (24 kHz) ─→ Realtime 세션 ─→ 도구 호출 → RobotBackend.run()
            │                  └─→ 응답 소리 ─→ 스피커 (StreamPlayer)
            └─ 로컬 Whisper(app/audio) ─→ 정지어 → stop()  (네트워크와 무관하게 바로 정지)

- 말이 끝났는지는 서버가 판단하고(server_vad) 바로 응답을 만든다.
- 로봇이 말하는 동안은 마이크 소리를 보내지 않는다(반이중). 로봇 목소리를 명령으로 받지 않기 위해서다.
  정지어는 로컬에서 계속 듣는다.
- 도구는 기존 명령 해석 모듈(app/agent)의 정의와 로봇 경계(RobotBackend)를 그대로 쓴다.
  로봇 동작은 별도 스레드에서 하나씩 실행하므로, 그동안에도 서버 이벤트와 정지어를 계속 받는다.
- 연결이 끊기면 다시 연결한다. 그동안 로컬 인식 결과는 고정 명령어 모드(app/agent/offline)로 처리한다.
"""
from __future__ import annotations

import json
import logging
import queue
import threading
import time
from typing import Callable

import numpy as np

from app.agent.agent import RULES, AgentReply, CommandAgent
from app.agent.config import AgentConfig
from app.agent.persona import PERSONAS, persona_prompt
from app.agent.robot import RobotBackend
from app.agent.tools import TOOLS_BY_NAME, ToolSpec, build_tools, validate_input
from app.audio.stopword import StopWordDetector

from .audio import decode_pcm16, encode_pcm16, resample
from .config import SAMPLE_RATE, RealtimeConfig
from .transport import RealtimeError, Transport, WebSocketTransport

log = logging.getLogger(__name__)

EventSink = Callable[[dict], None]

REALTIME_RULES = """음성 대화 규칙
- 사용자는 한국어로 말한다. 너도 항상 한국어로 말한다.
- 잘 안 들렸거나 뜻이 애매하면 짐작해서 로봇을 움직이지 말고 짧게 다시 묻는다.
- 후보 중 하나를 골라야 하는 질문은 반드시 ask_clarification 도구로 한다. 선택지가 화면에 표시된다. \
말로만 묻지 않는다.
- 도구를 부를 때는 아무 말 없이 바로 부른다. "찾아보겠습니다", "건네드리겠습니다" 같은 예고를 하지 않는다. \
모든 도구 결과를 받은 뒤 한 번만 말한다.
- 결과는 한 문장으로 말한다. "더 필요하면 말씀하세요" 같은 덧붙임, 다음 할 일 제안, 사용자 행동 안내는 하지 않는다."""

# 시험에서 말투가 어눌하다는 의견이 있어 발음·억양을 따로 지시한다
SPEAKING_STYLE = """목소리
- 서울 표준어 억양의 한국어 원어민처럼 말한다. 외국인 억양, 번역투 억양을 쓰지 않는다.
- 받침과 연음을 정확하게 발음하고, 문장 끝을 흐리지 않는다.
- 또박또박하되 기계처럼 끊어 읽지 않는다. 일상 대화 속도로 자연스럽게 이어 말한다.
- 숫자와 단위는 한국어로 읽는다(예: "2번 칸"은 "이 번 칸")."""

STOPPED = "멈췄습니다."
DISCONNECTED_MID_TASK = "작업 도중 연결이 끊겼어요. 로봇 상태를 확인해 주세요."

# 정지·끊김 과정에서 생기는 정상적인 오류 (이미 끝난 응답을 취소하는 등)
_IGNORED_ERRORS = {"response_cancel_not_active"}


def realtime_tool(spec: ToolSpec) -> dict:
    """도구 정의(app/agent/tools.py)를 Realtime API 함수 형식으로."""
    return {
        "type": "function",
        "name": spec.name,
        "description": spec.description,
        "parameters": {
            "type": "object",
            "properties": spec.properties,
            "required": spec.required,
            "additionalProperties": False,
        },
    }


class RealtimeSession:
    def __init__(
        self,
        robot: RobotBackend,
        cfg: RealtimeConfig | None = None,
        *,
        on_event: EventSink | None = None,
        player=None,
        notice=None,
        connect: Callable[[], Transport] | None = None,
        text_mode: bool = False,
        offline_agent: CommandAgent | None = None,
        inline_jobs: bool = False,
    ):
        """
        robot: 도구를 실제로 실행할 로봇 제어 모듈 (개발 중에는 MockRobot)
        player: 응답 소리를 재생할 StreamPlayer. text_mode면 None
        notice: 고정 문구("멈췄습니다." 등)를 로컬에서 말할 app.tts.Speaker. 네트워크 없이도 말한다
        connect: 연결을 만드는 함수 (시험에서는 가짜 연결)
        text_mode: 글자로 묻고 글자로 답한다 (마이크·스피커 없이 개발할 때)
        inline_jobs: 도구 실행을 별도 스레드 없이 바로 한다 (시험용)
        """
        self.cfg = cfg or RealtimeConfig()
        if self.cfg.persona not in PERSONAS:
            raise ValueError(f"모르는 페르소나: {self.cfg.persona}. 가능: {list(PERSONAS)}")
        self.robot = robot
        self.persona = self.cfg.persona
        self.on_event = on_event or (lambda e: None)
        self.player = player
        self.notice = notice
        self.text_mode = text_mode
        self._connect = connect or (lambda: WebSocketTransport.open(self.cfg))
        self.offline_agent = offline_agent or CommandAgent(
            robot, AgentConfig(offline=True, persona=self.persona), on_event=self.on_event)
        self._stop_words = StopWordDetector(self.cfg.stop_words)
        self._tools = build_tools(robot.capabilities)
        self._inline = inline_jobs

        self._ws: Transport | None = None
        self._send_lock = threading.Lock()
        self._connected = threading.Event()
        self._closing = threading.Event()
        self._fatal: str | None = None
        self._threads: list[threading.Thread] = []
        self._jobs: queue.Queue = queue.Queue()
        self._audio_in: queue.Queue = queue.Queue(maxsize=200)

        self._cancel = threading.Event()   # 정지어: 진행 중인 차례의 남은 도구를 건너뜀
        self._idle = threading.Event()     # 응답도 도구 실행도 없음 (text_mode에서 다음 입력을 기다릴 때)
        self._idle.set()
        self._hold_until = 0.0
        self._response_id: str | None = None
        self._out_item: str | None = None   # 지금 말하고 있는 응답 항목 (끊을 때 위치를 알림)
        self._n_calls = 0
        self._tool_names: list[str] = []
        self._asked: dict | None = None
        self._robot_moved = False
        self._turn_t0: float | None = None
        self._first_out = False

    # ---- 수명 주기 -------------------------------------------------------
    def start(self) -> None:
        self._spawn(self._read_loop, "realtime-reader")
        if not self._inline:
            self._spawn(self._job_loop, "realtime-robot")
        if not self.text_mode:
            self._spawn(self._audio_loop, "realtime-mic")

    def _spawn(self, target: Callable[[], None], name: str) -> None:
        t = threading.Thread(target=target, name=name, daemon=True)
        t.start()
        self._threads.append(t)

    def close(self) -> None:
        self._closing.set()
        ws = self._ws
        if ws is not None:
            try:
                ws.close()
            except Exception:  # noqa: BLE001
                pass
        self._jobs.put(None)
        self._audio_in.put(None)
        for t in self._threads:
            t.join(timeout=5)
        self._threads = []

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    @property
    def connected(self) -> bool:
        return self._connected.is_set()

    def wait_connected(self, timeout: float | None = None) -> bool:
        """연결될 때까지 기다린다. 키 오류처럼 다시 해도 안 되는 실패면 바로 False."""
        end = None if timeout is None else time.monotonic() + timeout
        while not self._connected.wait(0.1):
            if self._fatal or (end is not None and time.monotonic() > end):
                return False
        return True

    @property
    def fatal_error(self) -> str | None:
        return self._fatal

    def wait_idle(self, timeout: float | None = None) -> bool:
        return self._idle.wait(timeout)

    # ---- 바깥에서 부르는 것 ---------------------------------------------------
    def feed_audio(self, frame: np.ndarray, rate: int = 16000) -> None:
        """마이크 프레임(float32). 오디오 콜백에서 불러도 되도록 큐에 넣기만 한다."""
        try:
            self._audio_in.put_nowait((frame, rate))
        except queue.Full:
            pass   # 연결이 막혀 쌓이면 오래된 소리는 의미가 없다

    def send_text(self, text: str) -> None:
        """글자로 명령 (text_mode, 시험, 상태 화면 입력창)."""
        text = text.strip()
        if not text:
            return
        self._new_turn()
        self._idle.clear()
        if not self.connected:
            self._submit(lambda: self._offline(text, 1.0))
            return
        self._send({"type": "conversation.item.create",
                    "item": {"type": "message", "role": "user",
                             "content": [{"type": "input_text", "text": text}]}})
        self._send({"type": "response.create"})

    def on_local_transcript(self, t) -> None:
        """로컬 Whisper 인식 결과. 연결돼 있으면 서버가 같은 소리를 듣고 있으므로 무시한다."""
        if self.connected:
            return
        self.on_event({**t.to_event(), "source": "local"})
        self._submit(lambda: self._offline(t.text, t.confidence))

    def on_local_stop(self, t) -> None:
        """로컬 Whisper가 정지어를 들음."""
        self.on_event({**t.to_event(), "source": "local"})
        self.stop("voice")

    def stop(self, source: str = "voice") -> None:
        """정지. 소리 끊기 → 로봇 정지 → 서버 응답 취소 → '멈췄습니다'. 어느 스레드에서 불러도 된다."""
        self._hold_until = time.monotonic() + self.cfg.stop_hold_s
        if self.player is not None:
            self.player.clear()
        if self.notice is not None:
            self.notice.stop()
        try:
            self.robot.stop()
        finally:
            self._cancel.set()
            self.offline_agent.cancel()
            if self.connected:
                if self._response_id:
                    self._send({"type": "response.cancel"})
                if self._out_item and self.player is not None:
                    played_ms = int(self.player.played_samples * 1000 / SAMPLE_RATE)
                    self._send({"type": "conversation.item.truncate", "item_id": self._out_item,
                                "content_index": 0, "audio_end_ms": played_ms})
                if not self.text_mode:
                    self._send({"type": "input_audio_buffer.clear"})
            self._out_item = None
            self.on_event({"type": "estop", "source": source})
            self._reply(AgentReply(STOPPED, "cancelled"), speak_locally=True)

    @property
    def hold_remaining(self) -> float:
        """정지 직후 새 응답을 받지 않는 시간이 얼마나 남았는지(초)."""
        return max(0.0, self._hold_until - time.monotonic())

    def set_persona(self, name: str) -> None:
        """상태 화면에서 말투를 바꿀 때."""
        if name not in PERSONAS:
            raise ValueError(f"모르는 페르소나: {name}. 가능: {list(PERSONAS)}")
        self._set_persona(name)

    def refresh_tools(self) -> None:
        """로봇 능력이 바뀌었을 때 도구 목록과 지시문을 다시 보낸다."""
        self._tools = build_tools(self.robot.capabilities)
        self._send({"type": "session.update",
                    "session": {"type": "realtime", "instructions": self._instructions(),
                                "tools": [realtime_tool(t) for t in self._tools]}})

    # ---- 연결 ------------------------------------------------------------
    def _read_loop(self) -> None:
        delays = self.cfg.reconnect_delays_s
        failures = 0
        while not self._closing.is_set():
            try:
                ws = self._connect()
            except RealtimeError as e:
                self.on_event({"type": "realtime_error", "error": str(e), "fatal": e.fatal})
                if e.fatal:
                    self._fatal = str(e)
                    log.error("Realtime 연결 불가, 고정 명령어 모드로만 동작합니다: %s", e)
                    return
                log.warning("Realtime 연결 실패: %s", e)
                self._closing.wait(delays[min(failures, len(delays) - 1)])
                failures += 1
                continue
            failures = 0
            self._ws = ws
            try:
                self._send({"type": "session.update", "session": self._session_config()})
                self._connected.set()
                self.on_event({"type": "realtime_connected", "model": self.cfg.model})
                while not self._closing.is_set():
                    ev = ws.recv()
                    if ev is None:
                        break
                    try:
                        self._dispatch(ev)
                    except Exception:  # noqa: BLE001 - 이벤트 하나 때문에 연결을 끊지 않는다
                        log.exception("서버 이벤트 처리 실패: %s", ev.get("type"))
            except Exception as e:  # noqa: BLE001
                if not self._closing.is_set():
                    log.warning("Realtime 연결 오류: %s", e)
            finally:
                self._connected.clear()
                self._ws = None
                self._response_id = None
                self._out_item = None
                try:
                    ws.close()
                except Exception:  # noqa: BLE001
                    pass
            if self._closing.is_set():
                return
            self.on_event({"type": "realtime_disconnected"})
            log.warning("Realtime 연결이 끊겼습니다. 다시 연결합니다 (대화 기억은 새로 시작)")
            if self._jobs.empty():
                self._idle.set()
            self._closing.wait(delays[0])

    def _send(self, event: dict) -> bool:
        ws = self._ws
        if ws is None:
            return False
        try:
            with self._send_lock:
                ws.send(event)
            return True
        except Exception as e:  # noqa: BLE001 - 끊김은 읽기 쪽이 처리한다
            log.warning("Realtime 전송 실패 (%s): %s", event.get("type"), e)
            return False

    def _session_config(self) -> dict:
        c = self.cfg
        s: dict = {
            "type": "realtime",
            "instructions": self._instructions(),
            "output_modalities": ["text"] if self.text_mode else ["audio"],
            "tools": [realtime_tool(t) for t in self._tools],
            "tool_choice": "auto",
        }
        if self.text_mode:
            return s
        if c.turn_detection == "semantic_vad":
            td = {"type": "semantic_vad", "create_response": True, "interrupt_response": False}
        else:
            td = {"type": "server_vad", "threshold": c.vad_threshold, "silence_duration_ms": c.silence_ms,
                  "prefix_padding_ms": c.prefix_padding_ms, "create_response": True,
                  # 반이중이라 끼어들기는 정지어로만 한다
                  "interrupt_response": False}
        pcm = {"type": "audio/pcm", "rate": SAMPLE_RATE}
        audio_in: dict = {"format": pcm, "turn_detection": td}
        if c.transcribe_model:
            tr = {"model": c.transcribe_model, "prompt": c.transcribe_prompt}
            if c.transcribe_model in ("gpt-transcribe", "gpt-live-transcribe"):
                tr["languages"] = [c.language]
            else:
                tr["language"] = c.language
            audio_in["transcription"] = tr
        if c.noise_reduction:
            audio_in["noise_reduction"] = {"type": c.noise_reduction}
        s["audio"] = {"input": audio_in,
                      "output": {"format": pcm, "voice": c.voice, "speed": c.speed}}
        return s

    def _instructions(self) -> str:
        caps = ", ".join(sorted(self.robot.capabilities)) or "없음"
        style = "" if self.text_mode else f"{SPEAKING_STYLE}\n\n"
        return f"{RULES}\n\n{REALTIME_RULES}\n\n{style}로봇 능력: {caps}\n\n{persona_prompt(self.persona)}"

    # ---- 마이크 → 서버 -----------------------------------------------------
    def _audio_loop(self) -> None:
        target = SAMPLE_RATE * self.cfg.send_chunk_ms // 1000
        buf: list[np.ndarray] = []
        n = 0
        while True:
            item = self._audio_in.get()
            if item is None:
                return
            if not self._may_listen():
                buf, n = [], 0
                continue
            frame, rate = item
            x = resample(np.asarray(frame, dtype=np.float32), rate, SAMPLE_RATE)
            buf.append(x)
            n += x.size
            if n >= target:
                self._send({"type": "input_audio_buffer.append", "audio": encode_pcm16(np.concatenate(buf))})
                buf, n = [], 0

    def _may_listen(self) -> bool:
        """지금 마이크 소리를 서버에 보내도 되는가."""
        if not self.connected or time.monotonic() < self._hold_until:
            return False
        if self.player is not None and self.player.active:
            return False   # 로봇이 말하는 중 (반이중)
        return not (self.notice is not None and self.notice.speaking)

    # ---- 서버 이벤트 ----------------------------------------------------------
    def _dispatch(self, ev: dict) -> None:
        kind = ev.get("type", "")
        handler = _HANDLERS.get(kind)
        if handler is not None:
            handler(self, ev)

    def _on_error(self, ev: dict) -> None:
        err = ev.get("error") or {}
        if err.get("code") in _IGNORED_ERRORS:
            return
        log.warning("Realtime 오류: %s", err.get("message") or err)
        self.on_event({"type": "realtime_error", "error": err.get("message"), "code": err.get("code")})

    def _on_speech_started(self, ev: dict) -> None:
        if time.monotonic() < self._hold_until:
            return   # 정지어 자체의 소리. 새 차례로 보지 않는다 (취소 표시가 풀리면 남은 도구가 실행됨)
        self._new_turn()
        self.on_event({"type": "listening", "active": True})

    def _on_speech_stopped(self, ev: dict) -> None:
        self._turn_t0 = time.monotonic()
        self._first_out = False
        self._idle.clear()
        self.on_event({"type": "listening", "active": False})

    def _on_input_transcript(self, ev: dict) -> None:
        text = (ev.get("transcript") or "").strip()
        if not text:
            return
        word = self._stop_words.match(text)
        self.on_event({"type": "stt", "source": "realtime", "text": text, "stop_word": word})
        if word and time.monotonic() >= self._hold_until:
            self.stop("realtime_stt")   # 로컬 정지어 감지가 놓쳤을 때의 보조 경로

    def _on_response_created(self, ev: dict) -> None:
        rid = (ev.get("response") or {}).get("id")
        self._idle.clear()
        if time.monotonic() < self._hold_until:
            self._send({"type": "response.cancel", "response_id": rid} if rid else {"type": "response.cancel"})
            return
        self._response_id = rid

    def _on_output_item_added(self, ev: dict) -> None:
        item = ev.get("item") or {}
        if item.get("type") == "message" and item.get("role") == "assistant":
            self._out_item = item.get("id")
            if self.player is not None:
                self.player.mark()

    def _on_audio_delta(self, ev: dict) -> None:
        if self.player is None or self._cancel.is_set() or time.monotonic() < self._hold_until:
            return
        self._mark_first_output()
        self.player.feed(decode_pcm16(ev.get("delta", "")))

    def _on_text_delta(self, ev: dict) -> None:
        self._mark_first_output()

    def _on_reply_done(self, ev: dict) -> None:
        text = (ev.get("transcript") if "transcript" in ev else ev.get("text")) or ""
        if not text.strip() or self._cancel.is_set():
            return
        asked, self._asked = self._asked, None
        if asked:
            reply = AgentReply(text.strip(), "asked", options=list(asked.get("options", [])))
        else:
            reply = AgentReply(text.strip(), "done")
        self._reply(reply)

    def _on_response_done(self, ev: dict) -> None:
        resp = ev.get("response") or {}
        if resp.get("id") in (None, self._response_id):
            self._response_id = None
        usage = resp.get("usage") or {}
        calls = [o for o in resp.get("output") or [] if o.get("type") == "function_call"]
        self.on_event({"type": "llm", "status": resp.get("status"), "calls": len(calls),
                       "reason": (resp.get("status_details") or {}).get("reason"),
                       "input_tokens": usage.get("input_tokens"),
                       "output_tokens": usage.get("output_tokens")})
        if calls and resp.get("status") == "completed":
            self._submit(lambda: self._run_calls(calls))
        elif self._jobs.empty():
            self._idle.set()

    def _mark_first_output(self) -> None:
        if not self._first_out and self._turn_t0 is not None:
            self._first_out = True
            # 말이 끝난 뒤(또는 글자 명령 뒤) 첫 응답 소리까지. 도구 실행 시간도 들어간다
            self.on_event({"type": "first_output", "latency_s": round(time.monotonic() - self._turn_t0, 3)})

    # ---- 도구 실행 ---------------------------------------------------------
    def _submit(self, job: Callable[[], None]) -> None:
        if self._inline:
            job()
        else:
            self._jobs.put(job)

    def _job_loop(self) -> None:
        while True:
            job = self._jobs.get()
            if job is None:
                return
            # 끝나고 쉬는 상태가 되는 것은 서버의 다음 응답이 끝날 때(response.done)다.
            # 여기서 정하면 response.create를 보낸 직후라 아직 답이 안 왔는데 쉬는 것으로 보인다
            try:
                job()
            except Exception:  # noqa: BLE001 - 스레드가 죽지 않게
                log.exception("작업 실패")
                self._idle.set()

    def _run_calls(self, calls: list[dict]) -> None:
        limited = False
        for c in calls:
            if self._cancel.is_set():
                out = {"ok": False, "message": "사용자가 정지시켜 실행하지 않음"}
            elif self._n_calls >= self.cfg.max_tool_calls:
                out = {"ok": False, "message": "도구 호출 한도 초과로 실행하지 않음. 나눠서 말해 달라고 할 것"}
                limited = True
            else:
                self._n_calls += 1
                out = self._run_tool(c.get("name", ""), c.get("arguments") or "{}")
            sent = self._send({"type": "conversation.item.create",
                               "item": {"type": "function_call_output", "call_id": c.get("call_id"),
                                        "output": json.dumps(out, ensure_ascii=False)}})
            if not sent and self._robot_moved:
                self._reply(AgentReply(DISCONNECTED_MID_TASK, "error"), speak_locally=True)
                return
        if self._cancel.is_set():
            self._idle.set()
            return
        # 결과를 보고 다시 말하게 한다. 한도를 넘었으면 더 부르지 못하게 한다
        self._send({"type": "response.create", "response": {"tool_choice": "none"} if limited else {}})

    def _run_tool(self, name: str, raw_args: str) -> dict:
        spec = TOOLS_BY_NAME.get(name)
        if spec is None or spec not in self._tools:
            return {"ok": False, "message": f"'{name}' 도구는 지금 쓸 수 없음"}
        try:
            args = json.loads(raw_args)
        except json.JSONDecodeError:
            return {"ok": False, "message": "인자가 JSON이 아님"}
        problem = validate_input(spec, args)
        if problem:
            return {"ok": False, "message": f"잘못된 인자: {problem}"}
        self._tool_names.append(name)
        self.on_event({"type": "tool_call", "name": name, "args": args})

        if name == "ask_clarification":
            self._asked = args
            self.on_event({"type": "question", "question": args["question"], "options": args["options"]})
            return {"ok": True, "message": "질문을 화면에 표시함. 같은 질문을 짧게 소리 내어 묻고 사용자의 답을 기다린다. "
                                           "선택지를 번호로 읽지 않는다."}
        if name == "set_persona":
            self._set_persona(args["name"])
            return {"ok": True, "message": f"페르소나를 바꿈. 이제부터 이 말투를 따른다. {persona_prompt(self.persona)}"}

        self._robot_moved = True
        try:
            out = self.robot.run(name, args)
        except Exception as e:  # noqa: BLE001 - 로봇 쪽 예외도 모델에 실패로 알린다
            log.exception("도구 실행 실패: %s", name)
            out = {"ok": False, "message": f"실행 중 오류: {e}"}
        if not isinstance(out, dict):
            out = {"ok": False, "message": f"로봇 모듈이 딕셔너리가 아닌 값을 돌려줌: {out!r}"}
        self.on_event({"type": "tool_result", "name": name, **out})
        return out

    def _set_persona(self, name: str) -> None:
        self.persona = name
        self.offline_agent.persona = name
        self.on_event({"type": "persona", "name": name})
        # 지시문은 세션 중에 바꿀 수 있다. 목소리는 못 바꾼다(첫 소리 이후 고정)
        self._send({"type": "session.update", "session": {"type": "realtime", "instructions": self._instructions()}})

    # ---- 연결이 없을 때 -------------------------------------------------------
    def _offline(self, text: str, confidence: float) -> None:
        reply = self.offline_agent.handle(text, confidence)
        if self.offline_agent.persona != self.persona:
            self.persona = self.offline_agent.persona
        if reply.text:
            self._say_locally(reply.text)
        self._idle.set()

    # ---- 답 ---------------------------------------------------------------
    def _new_turn(self) -> None:
        self._cancel.clear()
        self._n_calls = 0
        self._tool_names = []
        self._robot_moved = False
        self._turn_t0 = time.monotonic()
        self._first_out = False

    def _reply(self, reply: AgentReply, speak_locally: bool = False) -> None:
        if self._turn_t0 is not None:
            reply.latency_s = time.monotonic() - self._turn_t0
        ev = reply.to_event()
        ev["tools"] = list(self._tool_names)
        self.on_event(ev)
        if speak_locally:
            self._say_locally(reply.text)

    def _say_locally(self, text: str) -> None:
        if self.notice is not None:
            self.notice.say(text, persona=self.persona)


_HANDLERS: dict[str, Callable[[RealtimeSession, dict], None]] = {
    "error": RealtimeSession._on_error,
    "input_audio_buffer.speech_started": RealtimeSession._on_speech_started,
    "input_audio_buffer.speech_stopped": RealtimeSession._on_speech_stopped,
    "conversation.item.input_audio_transcription.completed": RealtimeSession._on_input_transcript,
    "response.created": RealtimeSession._on_response_created,
    "response.output_item.added": RealtimeSession._on_output_item_added,
    "response.output_audio.delta": RealtimeSession._on_audio_delta,
    "response.output_text.delta": RealtimeSession._on_text_delta,
    "response.output_audio_transcript.done": RealtimeSession._on_reply_done,
    "response.output_text.done": RealtimeSession._on_reply_done,
    "response.done": RealtimeSession._on_response_done,
}
