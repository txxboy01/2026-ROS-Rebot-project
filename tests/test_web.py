"""상태 화면 서버(app/web) 시험. 마이크, 스피커, Claude API 없이 고정 명령어 모드로 돈다."""
from __future__ import annotations

import argparse
import json
import queue
import threading
import time

import pytest

pytest.importorskip("fastapi")
from fastapi import WebSocketDisconnect  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

from app.web import Console, Hub, create_app  # noqa: E402


def make_args(tmp_path, **kw):
    base = dict(voice=False, ptt=False, device=None, speaker_device=None, audio_device=None, offline=True,
                no_camera=False, persona="툴메이트", model=None, effort=None, tts="off",
                log=str(tmp_path / "events.jsonl"), step=0.0)
    base.update(kw)
    return argparse.Namespace(**base)


@pytest.fixture
def client(tmp_path):
    console = Console(make_args(tmp_path), Hub())
    with TestClient(create_app(console)) as c:
        c.console = console
        yield c


def read_until(ws, type_, limit=50):
    seen = []
    for _ in range(limit):
        e = ws.receive_json()
        seen.append(e)
        if e["type"] == type_:
            return e, seen
    raise AssertionError(f"{type_} 이벤트가 오지 않음: {[s['type'] for s in seen]}")


def test_index_page(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "/ws/events" in r.text


def test_snapshot_first(client):
    with client.websocket_connect("/ws/events") as ws:
        snap = ws.receive_json()
    assert snap["type"] == "snapshot"
    assert snap["persona"] == "툴메이트"
    assert "vision.top" in snap["capabilities"]
    assert len(snap["objects"]) == 6
    assert snap["estop"] is False


def test_command_goes_through_runner(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        ws.send_json({"type": "command", "text": "인사해"})
        stt, _ = read_until(ws, "stt")
        assert stt["source"] == "screen"
        call, _ = read_until(ws, "tool_call")
        assert call["name"] == "gesture"
        reply, seen = read_until(ws, "agent_reply")
        assert reply["status"] == "offline"
        states = [e["state"] for e in seen if e["type"] == "state"]
        assert "Executing" in states


def test_stop_word_typed_latches_estop_until_release(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        ws.send_json({"type": "command", "text": "멈춰"})
        estop, _ = read_until(ws, "estop")
        assert estop["source"] == "screen"
        assert client.console.estopped

        ws.send_json({"type": "command", "text": "인사해"})
        reply, seen = read_until(ws, "agent_reply")
        assert reply["status"] == "rejected"
        assert not any(e["type"] == "tool_call" for e in seen)

        ws.send_json({"type": "release"})
        check, _ = read_until(ws, "selfcheck")
        assert check["ok"] is True
        assert not client.console.estopped


def test_stop_button_calls_robot_stop(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        ws.send_json({"type": "stop", "source": "keyboard"})
        estop, _ = read_until(ws, "estop")
    assert estop["source"] == "keyboard"
    assert ("stop", {}) in client.console.robot.log


def test_persona_and_camera(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        ws.send_json({"type": "persona", "name": "집사"})
        e, _ = read_until(ws, "persona")
        assert e["name"] == "집사"
        ws.send_json({"type": "camera", "top": False})
        box, _ = read_until(ws, "toolbox")
    assert "vision.top" not in box["capabilities"]
    assert "pick_from_slot" in box["tools"] and "find_objects" not in box["tools"]
    assert client.console.agent.persona == "집사"


def test_reconnect_gets_history(client):
    with client.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        ws.send_json({"type": "command", "text": "인사해"})
        read_until(ws, "agent_reply")
    time.sleep(0.05)
    with client.websocket_connect("/ws/events") as ws:
        snap = ws.receive_json()
    types = [e["type"] for e in snap["history"]]
    assert "stt" in types and "agent_reply" in types


def test_world_puts_slot_objects_in_slot(tmp_path):
    console = Console(make_args(tmp_path), Hub())
    console.robot.objects["obj_1"].slot = "2번 칸"
    console.robot.objects["obj_3"].slot = "2번 칸"
    w = {o["id"]: o for o in console.world()}
    assert (w["obj_1"]["x"], w["obj_1"]["y"]) == (296, 0)
    assert (w["obj_3"]["x"], w["obj_3"]["y"]) != (296, 0)       # 같은 칸 두 번째는 옆으로
    console.close()


# ---- 정지 상태를 지키는지 ---------------------------------------------------------

class SlowRobot:
    """시작할 때 정지 신호를 지우는 로봇 (app/robot과 같은 방식). 신호가 겹치면 놓칠 수 있다."""
    capabilities = {"gripper"}

    def __init__(self):
        self.entered, self.go = threading.Event(), threading.Event()
        self._stop = threading.Event()
        self.runs = 0
        self.check = {"ok": True, "joints": 6}

    def run(self, tool, args):
        self.runs += 1
        self.entered.set()
        self.go.wait(2)
        self._stop.clear()
        stopped = self._stop.wait(2)
        return {"ok": not stopped, "message": "정지" if stopped else "끝까지 움직임"}

    def stop(self):
        self._stop.set()

    def self_check(self):
        return self.check


def test_stop_signal_lost_at_start_is_repeated(tmp_path):
    robot = SlowRobot()
    console = Console(make_args(tmp_path), Hub(), robot=robot)
    out = {}
    th = threading.Thread(target=lambda: out.update(console.guard.run("go_home", {})))
    th.start()
    robot.entered.wait(2)
    console.stop("screen")          # 로봇이 이 신호를 지우고 움직이기 시작한다
    robot.go.set()
    th.join(3)
    assert out == {"ok": False, "message": "정지"}


def test_robot_never_runs_while_estopped(tmp_path):
    robot = SlowRobot()
    console = Console(make_args(tmp_path), Hub(), robot=robot)
    console.stop("screen")
    assert console.guard.run("go_home", {})["ok"] is False
    assert robot.runs == 0


def test_release_refused_when_check_fails(tmp_path):
    robot = SlowRobot()
    robot.check = {"ok": False, "joints": 0, "error": "모터 응답 없음"}
    console = Console(make_args(tmp_path), Hub(), robot=robot)
    console.stop("screen")
    console.release()
    assert console.estopped and console.state == "EStop"
    robot.check = {"ok": True, "joints": 6}
    console.release()
    assert not console.estopped and console.state == "Idle"


def test_other_origin_is_rejected(client):
    with pytest.raises(WebSocketDisconnect):
        with client.websocket_connect("/ws/events", headers={"origin": "https://evil.example"}) as ws:
            ws.receive_json()
    with client.websocket_connect("/ws/events", headers={"origin": "http://testserver"}) as ws:
        assert ws.receive_json()["type"] == "snapshot"


# ---- 실제 로봇일 때 ---------------------------------------------------------------

def test_so101_layout_and_camera(tmp_path):
    from app.robot import RobotConfig, So101Robot
    from test_robot import FakeFollower

    robot = So101Robot(RobotConfig(motions_dir=tmp_path, follower_port="COM4"), follower=FakeFollower())
    robot.connect()
    console = Console(make_args(tmp_path), Hub(), robot=robot)
    snap = console.snapshot([])
    assert snap["robot"] == {"mock": False, "label": "SO-101", "port": "COM4"}
    x, y = snap["layout"]["slots"]["1번 칸"]
    assert abs(x - 213.5) < 1 and abs(y - 28.7) < 1        # 자세표의 쥐는 자세를 순기구학으로 푼 값
    console.set_camera(True)                                # 없는 카메라를 화면에서 켤 수 없다
    assert robot.capabilities == {"gripper"}


# ---- OpenAI Realtime 엔진 ----------------------------------------------------------

class FakeServer:
    """response.create를 받을 때마다 준비된 응답을 하나씩 돌려주는 가짜 서버."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.sent, self.q = [], queue.Queue()

    def send(self, ev):
        self.sent.append(ev)
        if ev["type"] == "response.create" and self.responses:
            for e in self.responses.pop(0):
                self.q.put(e)

    def recv(self):
        return self.q.get()

    def close(self):
        self.q.put(None)


def response(rid, text=None, *calls):
    evs = [{"type": "response.created", "response": {"id": rid}}]
    if text:
        evs.append({"type": "response.output_text.done", "text": text})
    out = [{"type": "function_call", "name": n, "call_id": f"{rid}_{n}", "arguments": json.dumps(a)} for n, a in calls]
    return evs + [{"type": "response.done", "response": {"id": rid, "status": "completed", "output": out}}]


def test_realtime_engine_interim_reply_does_not_end_turn(tmp_path):
    server = FakeServer(response("r1", "확인해 볼게요.", ("gesture", {"name": "wave"})), response("r2", "손을 흔들었어요."))
    console = Console(make_args(tmp_path, engine="realtime", offline=False), Hub(), realtime_connect=lambda: server)
    with TestClient(create_app(console)) as c, c.websocket_connect("/ws/events") as ws:
        assert ws.receive_json()["engine"]["name"] == "realtime"
        ws.send_json({"type": "command", "text": "손 흔들어"})
        seen = []
        while not (seen and seen[-1] == {"type": "state", "state": "Idle"}):
            e = ws.receive_json()
            seen.append({"type": "state", "state": e["state"]} if e["type"] == "state" else e)
    assert [e["state"] for e in seen if e["type"] == "state"] == ["Planning", "Report", "Executing", "Report", "Idle"]
    assert [e["ok"] for e in seen if e["type"] == "robot_result"] == [True]
    assert ("gesture", {"name": "wave"}) in console.robot.log


def test_realtime_engine_persona_and_tools(tmp_path):
    server = FakeServer()
    console = Console(make_args(tmp_path, engine="realtime", offline=False), Hub(), realtime_connect=lambda: server)
    with TestClient(create_app(console)) as c, c.websocket_connect("/ws/events") as ws:
        ws.receive_json()
        assert console.engine.session.wait_connected(2)
        ws.send_json({"type": "persona", "name": "집사"})
        read_until(ws, "persona")
        ws.send_json({"type": "camera", "top": False})
        read_until(ws, "toolbox")
    updates = [e["session"] for e in server.sent if e["type"] == "session.update"]
    assert "집사" in updates[-1]["instructions"]
    names = [t["name"] for t in updates[-1]["tools"]]
    assert "pick_from_slot" in names and "find_objects" not in names


def test_realtime_voice_wiring(tmp_path, monkeypatch):
    """마이크 소리는 서버로 가고, 정지 중에는 가지 않는다. 말이 끝나면 대기로 돌아온다."""
    import numpy as np

    import app.audio
    import app.audio.mic
    import app.realtime.audio

    class Player:
        active = False
        played_samples = 0

        def __init__(self, *a, **kw): pass
        def start(self): pass
        def close(self): pass
        def clear(self): pass
        def mark(self): pass
        def feed(self, x): pass

    class Mic:
        def __init__(self, cfg): self.cfg = cfg
        def start(self, on_frame): self.on_frame = on_frame
        def stop(self): pass

    class Listener:
        def __init__(self, *, on_transcript, on_stop, cfg, mic): self.mic = mic
        def start(self): self.mic.start(lambda frame: None)
        def close(self): self.mic.stop()

    monkeypatch.setattr(app.realtime.audio, "StreamPlayer", Player)
    monkeypatch.setattr(app.audio.mic, "Microphone", Mic)
    monkeypatch.setattr(app.audio, "VoiceListener", Listener)
    server = FakeServer()
    console = Console(make_args(tmp_path, engine="realtime", offline=False, voice=True), Hub(),
                      realtime_connect=lambda: server)
    console.start()
    try:
        assert console.engine.session.wait_connected(2)
        mic = console.engine.listener.mic.mic
        sound = lambda: [e for e in server.sent if e["type"] == "input_audio_buffer.append"]  # noqa: E731

        def speak():
            for _ in range(20):
                mic.on_frame(np.zeros(512, dtype=np.float32))
            time.sleep(0.2)

        speak()
        n = len(sound())
        assert n > 0
        server.q.put({"type": "input_audio_buffer.speech_started"})
        server.q.put({"type": "input_audio_buffer.speech_stopped"})
        for e in response("r1", "네, 듣고 있어요."):
            server.q.put(e)
        time.sleep(0.3)
        assert console.state == "Idle"
        console.stop("screen")
        console.engine.session._hold_until = 0      # 정지 직후 잠깐이 지난 뒤에도
        speak()
        assert len(sound()) == n
    finally:
        console.close()
