"""상태 화면이 쓰는 대화 엔진 두 가지와, 정지 상태를 지키는 로봇 문지기.

    realtime  app/realtime. OpenAI Realtime API 하나로 듣기·해석·말하기 (OPENAI_API_KEY)
    claude    app/agent + app/tts. Whisper → Claude → 음성 안내 (ANTHROPIC_API_KEY). --offline이면 고정 명령어

Console은 엔진이 무엇인지 몰라도 되도록 아래 메서드만 쓴다.
    start() close() submit(문장) stop(경로) set_persona(이름) refresh_tools() persona speaking info()
"""
from __future__ import annotations

import logging
import queue
import threading
import time
from typing import Callable

from app.agent import AgentConfig, CommandAgent, VoiceCommandRunner

log = logging.getLogger(__name__)


class GuardedRobot:
    """로봇 앞에 서서 비상 정지 중에는 어떤 동작도 시작하지 못하게 한다.

    정지 신호가 동작 시작과 겹치면 로봇 모듈이 신호를 지우고 움직일 수 있다. 그래서 정지 뒤에도
    진행 중인 동작이 실제로 끝날 때까지 정지 신호를 되풀이해 보낸다.
    """

    def __init__(self, robot, blocked: Callable[[], bool], on_result: Callable[[str, dict], None] | None = None):
        self._robot = robot
        self._blocked = blocked
        self._on_result = on_result or (lambda tool, out: None)
        self._done = threading.Event()
        self._done.set()

    def __getattr__(self, name):        # describe(), objects 등은 그대로 넘긴다
        return getattr(self._robot, name)

    @property
    def capabilities(self) -> set[str]:
        return self._robot.capabilities

    @property
    def busy(self) -> bool:
        return not self._done.is_set()

    def wait_done(self, timeout: float) -> bool:
        return self._done.wait(timeout)

    def run(self, tool: str, args: dict) -> dict:
        self._done.clear()
        try:
            if self._blocked():
                out = {"ok": False, "message": "비상 정지 중이라 실행하지 않았습니다"}
            else:
                out = self._robot.run(tool, args)
        except Exception as e:
            self._on_result(tool, {"ok": False, "message": f"실행 중 오류: {e}"})
            raise
        finally:
            self._done.set()
        self._on_result(tool, out if isinstance(out, dict) else {"ok": False})
        return out

    def stop(self) -> None:
        self._robot.stop()

    def insist_stop(self) -> None:
        """진행 중인 동작이 끝날 때까지 정지 신호를 되풀이한다. 바로 돌아온다."""
        if self.busy:
            threading.Thread(target=self._insist, name="web-stop", daemon=True).start()

    def _insist(self) -> None:
        while self._blocked() and not self._done.wait(0.05):
            self._robot.stop()


class ClaudeEngine:
    """`python -m app.agent`의 run_voice와 같은 연결."""

    name = "claude"

    def __init__(self, console, robot):
        from app.agent.__main__ import make_speaker

        self.console = console
        args = self.args = console.args
        cfg = AgentConfig(offline=args.offline, persona=args.persona)
        if args.model:
            cfg.model = args.model
        if args.effort:
            cfg.effort = args.effort
        self.agent = CommandAgent(robot, cfg, on_event=console.events)
        self.speaker = make_speaker(args, console.events)
        self.runner = VoiceCommandRunner(self.agent, on_reply=self._on_reply, on_event=console.events,
                                         interrupt=self.speaker.stop if self.speaker is not None else None)
        self.listener = None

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
        c = self.console
        self.listener = VoiceListener(on_transcript=self._heard, on_stop=self.runner.on_stop, cfg=vcfg,
                                      push_to_talk=self.args.ptt,
                                      on_speech_start=c.speech_start, on_speech_end=c.speech_end)
        if self.speaker is not None:
            # 로봇이 말하는 동안은 명령을 받지 않는다 (정지어는 계속 듣는다)
            self.speaker.on_mute = self.listener.set_muted
        self.listener.start()
        print("마이크 준비됨", flush=True)

    def _heard(self, t) -> None:
        if self.console.estopped:
            self.console.reject(t.to_event())
        else:
            self.runner.on_transcript(t)

    def _on_reply(self, r) -> None:
        from app.agent.__main__ import speak

        speak(self.speaker, self.agent, r)

    # ---- Console이 부르는 것 ----
    @property
    def persona(self) -> str:
        return self.agent.persona

    @property
    def speaking(self) -> bool:
        """답을 소리로 읽는가. 그렇다면 tts_end가 올 때까지 '응답' 단계에 머문다."""
        return self.speaker is not None

    def submit(self, t) -> None:
        self.runner.on_transcript(t)

    def stop(self, source: str) -> None:
        self.runner.stop(source=source)

    def set_persona(self, name: str) -> None:
        self.agent.set_persona(name)

    def refresh_tools(self) -> None:
        self.agent.new_session()       # 도구 목록이 바뀌므로 대화를 새로 시작

    def ptt(self, down: bool) -> None:
        if self.listener is None:
            return
        if down:
            self.listener.begin_utterance()
        else:
            self.listener.end_utterance()

    def info(self) -> dict:
        offline = bool(self.args.offline)
        return {"name": self.name, "label": "고정 명령어" if offline else "Claude",
                "model": None if offline else self.agent.cfg.model, "connected": True, "offline": offline}


class RealtimeEngine:
    """`python -m app.realtime`과 같은 연결. --voice가 없으면 글자로 묻고 글자로 답한다."""

    name = "realtime"

    def __init__(self, console, robot, connect=None):
        from app.realtime.config import RealtimeConfig
        from app.realtime.session import RealtimeSession

        self.console = console
        args = self.args = console.args
        cfg = self.cfg = RealtimeConfig(persona=args.persona)
        if args.model:
            cfg.model = args.model
        self.player = self.notice = self.listener = self._mic = None
        if args.voice:
            from app.realtime.audio import StreamPlayer
            from app.tts import TTSConfig, build_speaker

            self.player = StreamPlayer(args.speaker_device, tail_s=cfg.tail_s)
            if args.tts != "off":       # "멈췄습니다" 같은 고정 문구는 네트워크 없이 로컬에서 말한다
                self.notice = build_speaker(TTSConfig(engine="sapi", device=args.speaker_device),
                                            on_event=console.events)
        self.session = RealtimeSession(robot, cfg, on_event=console.events, player=self.player,
                                       notice=self.notice, connect=connect, text_mode=not args.voice)
        self._texts: queue.Queue = queue.Queue()
        self._epoch = 0                 # 정지할 때마다 늘어난다. 그 전에 받은 문장은 버린다
        self._worker: threading.Thread | None = None

    def start(self) -> None:
        if self.notice is not None:
            self.notice.start()
            threading.Thread(target=self.notice.prewarm, kwargs={"personas": [self.cfg.persona]},
                             daemon=True).start()
        if self.player is not None:
            self.player.start()
        self.session.start()
        self._worker = threading.Thread(target=self._send_loop, name="web-text", daemon=True)
        self._worker.start()
        if self.args.voice:
            self._start_mic()

    def close(self) -> None:
        self._texts.put(None)
        if self.listener is not None:
            self.listener.close()
        elif self._mic is not None:
            self._mic.stop()
        self.session.close()
        if self.player is not None:
            self.player.close()
        if self.notice is not None:
            self.notice.close()

    def _start_mic(self) -> None:
        from app.audio import VoiceConfig, VoiceListener
        from app.audio.mic import Microphone
        from app.realtime.__main__ import _TeeMic

        vcfg = VoiceConfig()
        if self.args.device:
            vcfg.audio.device = self.args.device
        mic = Microphone(vcfg.audio)
        if getattr(self.args, "no_local_stop", False):
            self._mic = mic
            mic.start(self._feed)
        else:
            print("정지어 감지용 음성 인식 모델 불러오는 중...", flush=True)
            self.listener = VoiceListener(on_transcript=self._heard_locally, on_stop=self.session.on_local_stop,
                                          cfg=vcfg, mic=_TeeMic(mic, self._feed))
            if self.notice is not None:
                self.notice.on_mute = self.listener.set_muted
            self.listener.start()
        print("마이크 준비됨", flush=True)

    def _feed(self, frame, rate: int = 16000) -> None:
        if not self.console.estopped:   # 정지 중에는 소리를 서버로 보내지 않는다. 정지어는 로컬에서 계속 듣는다
            self.session.feed_audio(frame, rate)

    def _heard_locally(self, t) -> None:
        if self.session.connected:
            return                      # 서버가 같은 소리를 듣고 있다
        if self.console.estopped:
            self.console.reject(t.to_event())
        else:
            self.session.on_local_transcript(t)

    def _send_loop(self) -> None:
        """입력창 문장을 하나씩 보낸다. 앞 응답이 끝나기 전에 보내면 서버가 거부한다."""
        first = True
        while True:
            item = self._texts.get()
            if item is None:
                return
            t, epoch = item
            if first:
                self.session.wait_connected(10)
                first = False
            self.session.wait_idle(60)
            time.sleep(self.session.hold_remaining)   # 정지 직후에 보낸 명령은 취소된다
            if epoch == self._epoch and not self.console.estopped:
                self.console.events(t.to_event())     # 앞 명령의 결과와 섞이지 않게, 보낼 때 기록한다
                self.session.send_text(t.text)

    # ---- Console이 부르는 것 ----
    @property
    def persona(self) -> str:
        return self.session.persona

    @property
    def speaking(self) -> bool:
        return self.player is not None and self.player.active

    def submit(self, t) -> None:
        self._texts.put((t, self._epoch))

    def stop(self, source: str) -> None:
        self._epoch += 1
        self.session.stop(source)

    def set_persona(self, name: str) -> None:
        self.session.set_persona(name)

    def refresh_tools(self) -> None:
        self.session.refresh_tools()

    def ptt(self, down: bool) -> None:
        pass                            # 말의 시작과 끝은 서버가 판단한다

    def info(self) -> dict:
        return {"name": self.name, "label": "OpenAI Realtime", "model": self.cfg.model,
                "connected": self.session.connected, "offline": False}
