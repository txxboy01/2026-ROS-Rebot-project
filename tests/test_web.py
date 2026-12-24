"""상태 화면 서버(app/web) 시험. 마이크, 스피커, Claude API 없이 고정 명령어 모드로 돈다."""
from __future__ import annotations

import argparse
import time

import pytest

pytest.importorskip("fastapi")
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
