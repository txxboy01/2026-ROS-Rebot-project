"""Realtime 음성 대화 모듈 단위 시험. 서버 대신 보낸 이벤트를 모아 두는 가짜 연결을 쓴다."""
import base64
import json
import time

import numpy as np

from app.agent.robot import MockRobot
from app.realtime.audio import decode_pcm16, encode_pcm16, resample
from app.realtime.config import RealtimeConfig
from app.realtime.session import STOPPED, RealtimeSession, realtime_tool
from app.agent.tools import TOOLS_BY_NAME


class FakeWS:
    def __init__(self):
        self.sent = []

    def send(self, event):
        self.sent.append(event)

    def recv(self):
        return None

    def close(self):
        pass

    def types(self):
        return [e["type"] for e in self.sent]

    def last(self, kind):
        return [e for e in self.sent if e["type"] == kind][-1]


class FakePlayer:
    def __init__(self):
        self.fed = []
        self.cleared = 0
        self.active = False
        self.played_samples = 0

    def feed(self, x):
        self.fed.append(x)

    def clear(self):
        self.cleared += 1

    def mark(self):
        self.played_samples = 0


class FakeNotice:
    def __init__(self):
        self.said = []
        self.speaking = False

    def say(self, text, persona=None):
        self.said.append(text)

    def stop(self):
        pass


def make(robot=None, connected=True, text_mode=False, cfg=None, **kw):
    robot = robot or MockRobot()
    events = []
    ws = FakeWS()
    s = RealtimeSession(robot, cfg or RealtimeConfig(), on_event=events.append, player=None if text_mode else FakePlayer(),
                        notice=FakeNotice(), connect=lambda: ws, text_mode=text_mode, inline_jobs=True, **kw)
    if connected:
        s._ws = ws
        s._connected.set()
    return s, ws, robot, events


def call(tool, i=0, **args):
    return {"type": "function_call", "name": tool, "call_id": f"call_{tool}_{i}", "arguments": json.dumps(args)}


def done(*calls, status="completed", rid="resp_1"):
    return {"type": "response.done", "response": {"id": rid, "status": status, "output": list(calls)}}


def outputs(ws):
    return [json.loads(e["item"]["output"]) for e in ws.sent
            if e["type"] == "conversation.item.create" and e["item"]["type"] == "function_call_output"]


# ---- 세션 설정 --------------------------------------------------------------
def test_tool_schema_converted_to_realtime_function():
    t = realtime_tool(TOOLS_BY_NAME["hand_over"])
    assert t["type"] == "function" and t["name"] == "hand_over"
    assert t["parameters"]["required"] == ["target_id"]
    assert t["parameters"]["additionalProperties"] is False


def test_session_config_audio_and_tools():
    s, ws, _, _ = make()
    cfg = s._session_config()
    assert cfg["type"] == "realtime" and cfg["output_modalities"] == ["audio"]
    assert cfg["audio"]["input"]["format"] == {"type": "audio/pcm", "rate": 24000}
    assert cfg["audio"]["input"]["turn_detection"]["interrupt_response"] is False
    assert cfg["audio"]["input"]["transcription"]["languages"] == ["ko"]
    assert cfg["audio"]["output"]["voice"] == "marin"
    assert "툴메이트" in cfg["instructions"]
    names = {t["name"] for t in cfg["tools"]}
    assert {"find_objects", "hand_over", "ask_clarification"} <= names
    assert "pick_from_slot" not in names          # 카메라가 있으면 대체 도구는 숨김


def test_text_mode_config_has_no_audio():
    s, _, _, _ = make(text_mode=True)
    cfg = s._session_config()
    assert cfg["output_modalities"] == ["text"] and "audio" not in cfg


def test_no_camera_profile_changes_tools():
    s, _, _, _ = make(robot=MockRobot(capabilities={"gripper"}))
    names = {t["name"] for t in s._session_config()["tools"]}
    assert "pick_from_slot" in names and "find_objects" not in names


# ---- 도구 호출 흐름 ------------------------------------------------------------
def test_function_calls_run_on_robot_and_continue_response():
    s, ws, robot, events = make()
    s._dispatch(done(call("find_objects", kind="screwdriver")))
    assert outputs(ws)[-1]["objects"][0]["id"] == "obj_4"
    assert ws.types()[-1] == "response.create"

    s._dispatch(done(call("hand_over", target_id="obj_4")))
    assert ("hand_over", {"target_id": "obj_4"}) in robot.log
    assert outputs(ws)[-1]["ok"] is True

    s._dispatch({"type": "response.output_audio_transcript.done", "transcript": "드라이버 드렸습니다."})
    reply = [e for e in events if e["type"] == "agent_reply"][-1]
    assert reply["text"] == "드라이버 드렸습니다." and reply["status"] == "done"
    assert reply["tools"] == ["find_objects", "hand_over"]


def test_bad_arguments_are_reported_not_run():
    s, ws, robot, _ = make()
    s._dispatch(done(call("hand_over", target="obj_4"), call("teleport")))
    outs = outputs(ws)
    assert "잘못된 인자" in outs[0]["message"] and "쓸 수 없음" in outs[1]["message"]
    assert robot.log == []


def test_unavailable_tool_rejected():
    s, ws, robot, _ = make(robot=MockRobot(capabilities={"gripper"}))
    s._dispatch(done(call("find_objects")))
    assert outputs(ws)[0]["ok"] is False and robot.log == []


def test_ask_clarification_marks_reply_as_question():
    s, ws, robot, events = make()
    s._dispatch(done(call("ask_clarification", question="어느 쪽 빨간 블록이요?", options=["왼쪽", "오른쪽"])))
    assert ws.types()[-1] == "response.create"     # 모델이 질문을 소리 내어 말하게
    s._dispatch({"type": "response.output_audio_transcript.done", "transcript": "어느 쪽 빨간 블록이요?"})
    reply = [e for e in events if e["type"] == "agent_reply"][-1]
    assert reply["status"] == "asked" and reply["options"] == ["왼쪽", "오른쪽"]
    assert robot.log == []


def test_tool_call_limit_blocks_more_calls():
    s, ws, robot, _ = make(cfg=RealtimeConfig(max_tool_calls=2))
    s._new_turn()
    s._dispatch(done(*[call("gesture", i, name="nod") for i in range(3)]))
    assert len(robot.log) == 2
    assert "한도" in outputs(ws)[2]["message"]
    assert ws.last("response.create")["response"] == {"tool_choice": "none"}


def test_set_persona_updates_instructions():
    s, ws, _, events = make()
    s._dispatch(done(call("set_persona", name="집사")))
    assert s.persona == "집사"
    update = ws.last("session.update")
    assert "'집사'" in update["session"]["instructions"]
    assert {"type": "persona", "name": "집사"} in events


def test_cancelled_response_does_not_run_calls():
    s, ws, robot, _ = make()
    s._dispatch(done(call("go_home"), status="cancelled"))
    assert robot.log == [] and outputs(ws) == []


# ---- 정지 ---------------------------------------------------------------
def test_stop_cancels_response_and_skips_remaining_tools():
    s, ws, robot, events = make()
    s._dispatch({"type": "response.created", "response": {"id": "resp_1"}})
    s._dispatch({"type": "response.output_item.added", "item": {"id": "item_1", "type": "message", "role": "assistant"}})
    s.player.played_samples = 24000
    s.stop()

    assert ("stop", {}) in robot.log
    assert s.player.cleared == 1
    assert ws.types()[:3] == ["response.cancel", "conversation.item.truncate", "input_audio_buffer.clear"]
    assert ws.last("conversation.item.truncate")["audio_end_ms"] == 1000
    assert s.notice.said == [STOPPED]
    assert [e for e in events if e["type"] == "agent_reply"][-1]["status"] == "cancelled"

    # 취소 전에 끝난 응답의 도구 호출은 실행하지 않고, 다시 말하게 하지도 않는다
    n = len(ws.sent)
    s._dispatch(done(call("hand_over", target_id="obj_4")))
    assert ("hand_over", {"target_id": "obj_4"}) not in robot.log
    assert "정지" in outputs(ws)[-1]["message"]
    assert "response.create" not in ws.types()[n:]


def test_stop_between_tools_skips_rest():
    robot = MockRobot()
    s, ws, _, _ = make(robot=robot)
    orig = robot.run

    def run_then_stop(tool, args):
        out = orig(tool, args)
        s.stop()
        return out

    robot.run = run_then_stop
    s._dispatch(done(call("gesture", 0, name="nod"), call("go_home", 1)))
    assert [t for t, _ in robot.log if t != "stop"] == ["gesture"]


def test_responses_started_right_after_stop_are_cancelled():
    s, ws, _, _ = make()
    s.stop()
    s._dispatch({"type": "input_audio_buffer.speech_started"})
    assert s._cancel.is_set()             # 정지어 자체의 소리로 취소 표시가 풀리면 안 됨
    s._dispatch({"type": "response.created", "response": {"id": "resp_9"}})
    assert ws.last("response.cancel") == {"type": "response.cancel", "response_id": "resp_9"}
    s._dispatch({"type": "response.output_audio.delta", "delta": encode_pcm16(np.zeros(240))})
    assert s.player.fed == []


def test_stop_word_in_server_transcript_stops_robot():
    s, ws, robot, _ = make()
    s._dispatch({"type": "conversation.item.input_audio_transcription.completed", "transcript": "아 멈춰!"})
    assert ("stop", {}) in robot.log


def test_new_turn_after_hold_clears_cancel():
    s, _, _, _ = make()
    s.stop()
    s._hold_until = time.monotonic() - 1
    s._dispatch({"type": "input_audio_buffer.speech_started"})
    assert not s._cancel.is_set()


# ---- 마이크 / 스피커 ----------------------------------------------------------
def test_audio_sent_only_when_robot_not_speaking():
    s, ws, _, _ = make(cfg=RealtimeConfig(send_chunk_ms=30))
    s.player.active = True
    assert not s._may_listen()
    s.player.active = False
    assert s._may_listen()
    s.notice.speaking = True
    assert not s._may_listen()


def test_audio_loop_resamples_and_batches():
    s, ws, _, _ = make(cfg=RealtimeConfig(send_chunk_ms=60))
    for _ in range(4):                    # 30 ms × 4 = 120 ms → 60 ms 묶음 2개
        s.feed_audio(np.full(480, 0.1, dtype=np.float32), 16000)
    s._audio_in.put(None)
    s._audio_loop()
    appends = [e for e in ws.sent if e["type"] == "input_audio_buffer.append"]
    assert len(appends) == 2
    pcm = np.frombuffer(base64.b64decode(appends[0]["audio"]), dtype="<i2")
    assert pcm.size == 1440 and abs(pcm[100] / 32767 - 0.1) < 1e-3


def test_audio_delta_goes_to_player():
    s, _, _, events = make()
    s._turn_t0 = time.monotonic()
    s._dispatch({"type": "response.output_audio.delta", "delta": encode_pcm16(np.full(240, 0.5))})
    assert s.player.fed[0].size == 240
    assert any(e["type"] == "first_output" for e in events)


def test_pcm_roundtrip_and_resample():
    x = np.linspace(-1, 1, 480, dtype=np.float32)
    assert np.allclose(decode_pcm16(encode_pcm16(x)), x, atol=1e-4)
    assert resample(x, 16000, 24000).size == 720
    assert resample(x, 24000, 24000) is not None


# ---- 연결이 없을 때 ------------------------------------------------------------
def test_offline_fallback_when_disconnected():
    s, ws, robot, _ = make(connected=False)
    s.send_text("인사해")
    assert ("gesture", {"name": "greet"}) in robot.log
    assert s.notice.said and ws.sent == []


def test_local_transcript_ignored_while_connected():
    from app.audio.stt import Transcript

    s, _, robot, _ = make()
    s.on_local_transcript(Transcript("인사해", 0.9, "ko", 0, 1, 0.1))
    assert robot.log == []


def test_text_command_sends_item_and_response():
    s, ws, _, _ = make(text_mode=True)
    s.send_text("드라이버 줘")
    assert ws.types() == ["conversation.item.create", "response.create"]
    assert ws.sent[0]["item"]["content"][0] == {"type": "input_text", "text": "드라이버 줘"}


def test_text_reply_done_event():
    s, _, _, events = make(text_mode=True)
    s._dispatch({"type": "response.output_text.done", "text": "네, 드렸습니다."})
    assert [e for e in events if e["type"] == "agent_reply"][-1]["text"] == "네, 드렸습니다."


def test_missing_key_is_fatal_and_stops_retrying():
    from app.realtime.transport import RealtimeError

    def fail():
        raise RealtimeError("키 없음", fatal=True)

    s = RealtimeSession(MockRobot(), RealtimeConfig(), connect=fail, text_mode=True, inline_jobs=True)
    s.start()
    assert s.wait_connected(timeout=2) is False
    assert s.fatal_error == "키 없음"
    s.close()
