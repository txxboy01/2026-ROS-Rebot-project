"""음성 안내 모듈 단위 시험. 클로바·스피커 없이 가짜 엔진과 가짜 재생기를 쓴다."""
import io
import threading
import time
import urllib.error
import urllib.parse

import numpy as np
import pytest

from app.agent.agent import AgentReply, CommandAgent
from app.agent.config import AgentConfig
from app.agent.robot import MockRobot
from app.agent.runner import VoiceCommandRunner
from app.tts import config as tts_config
from app.tts.config import TTSConfig, load_env_file
from app.tts.engines import Audio, ClovaEngine, TTSError, decode_wav, encode_wav
from app.tts.speaker import Speaker, build_speaker
from app.tts.text import clean, split_sentences
from app.tts.voices import Voice, voice_for


# ---- 가짜 --------------------------------------------------------------
class FakeEngine:
    def __init__(self, name="fake", fail=None, delay=0.0):
        self.name = name
        self.fail = fail          # TTSError를 던질지
        self.delay = delay
        self.calls = []

    def synthesize(self, text, voice):
        self.calls.append((text, voice.speaker))
        time.sleep(self.delay)
        if self.fail is not None:
            raise self.fail
        return Audio(np.zeros(240, dtype=np.float32), 24000)


class FakePlayer:
    """play()는 stop()이 오거나 duration_s가 지나면 끝난다."""

    def __init__(self, duration_s=0.0):
        self.duration_s = duration_s
        self.played = []
        self.started = threading.Event()
        self._stop = threading.Event()

    def play(self, audio):
        self._stop.clear()
        self.played.append(audio)
        self.started.set()
        return not self._stop.wait(self.duration_s)

    def stop(self):
        self._stop.set()


def make_speaker(engine=None, fallback=None, player=None, **cfg):
    mutes = []
    events = []
    cfg.setdefault("tail_s", 0.05)
    sp = Speaker(engine or FakeEngine(), fallback, player or FakePlayer(), TTSConfig(**cfg),
                 on_mute=mutes.append, on_event=events.append, use_cache=False)
    return sp, mutes, events


def wait_until(cond, timeout=2.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


# ---- 문장 다듬기 ---------------------------------------------------------
def test_clean_removes_ids_and_markdown():
    assert clean("**obj_3을** 드렸습니다.") == "을 드렸습니다."
    assert clean("  여러   줄\n문장 ") == "여러 줄 문장"


def test_split_sentences():
    assert split_sentences("빨간 블록 드렸습니다. 더 필요하세요?") == ["빨간 블록 드렸습니다.", "더 필요하세요?"]
    assert split_sentences("") == []


def test_split_long_sentence_under_limit():
    long = ", ".join(["드라이버를 1번 칸에 넣었습니다"] * 20)
    parts = split_sentences(long, max_len=50)
    assert len(parts) > 1
    assert all(len(p) <= 50 for p in parts)
    assert "".join(parts).replace(" ", "") == long.replace(" ", "")


def test_split_word_without_spaces():
    parts = split_sentences("가" * 450, max_len=200)
    assert [len(p) for p in parts] == [200, 200, 50]


# ---- 목소리 --------------------------------------------------------------
def test_voice_params_and_ranges():
    assert Voice("nara").params() == {"speaker": "nara"}
    v = Voice("vdain", speed=2, emotion=1, emotion_strength=0)
    assert v.params() == {"speaker": "vdain", "speed": "2", "emotion": "1", "emotion-strength": "0"}
    with pytest.raises(ValueError):
        Voice("nara", speed=11)
    with pytest.raises(ValueError):
        Voice("nminsang", emotion=2)          # 감정 미지원 화자
    with pytest.raises(ValueError):
        Voice("nara", emotion=1, emotion_strength=1)   # nara는 감정 강도 미지원


def test_every_persona_has_voice():
    from app.agent.persona import PERSONAS
    from app.tts.voices import PERSONA_VOICES

    assert set(PERSONAS) == set(PERSONA_VOICES)
    assert voice_for("없는 페르소나") == voice_for("툴메이트")


# ---- wav ----------------------------------------------------------------
def test_wav_round_trip():
    a = Audio(np.linspace(-0.5, 0.5, 1000, dtype=np.float32), 16000)
    b = decode_wav(encode_wav(a))
    assert b.sample_rate == 16000
    assert np.allclose(a.samples, b.samples, atol=1e-4)


def test_decode_wav_rejects_garbage():
    with pytest.raises(TTSError):
        decode_wav(b"not a wav")


# ---- 클로바 요청 ----------------------------------------------------------
class FakeResponse(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def clova(opener, **cfg):
    return ClovaEngine(TTSConfig(client_id="id", client_secret="secret", **cfg), opener=opener)


def test_clova_request_format():
    sent = {}

    def opener(req, timeout):
        sent["req"], sent["timeout"] = req, timeout
        return FakeResponse(encode_wav(Audio(np.zeros(10, dtype=np.float32), 24000)))

    audio = clova(opener, timeout_s=3.0).synthesize("안녕하세요", Voice("nara", speed=-1))
    req = sent["req"]
    assert req.full_url == "https://naveropenapi.apigw.ntruss.com/tts-premium/v1/tts"
    assert req.get_method() == "POST"
    assert req.get_header("X-ncp-apigw-api-key-id") == "id"
    assert req.get_header("X-ncp-apigw-api-key") == "secret"
    assert req.get_header("Content-type") == "application/x-www-form-urlencoded"
    form = dict(urllib.parse.parse_qsl(req.data.decode("utf-8")))
    assert form == {"speaker": "nara", "speed": "-1", "text": "안녕하세요",
                    "format": "wav", "sampling-rate": "24000"}
    assert sent["timeout"] == 3.0
    assert audio.sample_rate == 24000


def test_clova_error_code():
    def opener(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 400, "Bad Request", {},
                                     io.BytesIO(b'{"error":{"errorCode":"VS18","message":"..."}}'))

    with pytest.raises(TTSError) as e:
        clova(opener).synthesize("문장", Voice("nara"))
    assert e.value.code == "VS18" and e.value.status == 400
    assert "200자" in str(e.value)


def test_clova_network_error():
    def opener(req, timeout):
        raise urllib.error.URLError("timed out")

    with pytest.raises(TTSError) as e:
        clova(opener).synthesize("문장", Voice("nara"))
    assert e.value.status is None


def test_clova_needs_credentials(monkeypatch):
    monkeypatch.delenv(tts_config.ENV_CLIENT_ID, raising=False)
    monkeypatch.delenv(tts_config.ENV_CLIENT_SECRET, raising=False)
    with pytest.raises(TTSError):
        ClovaEngine(TTSConfig())


def test_load_env_file(tmp_path, monkeypatch):
    monkeypatch.delenv("NCP_CLOVA_CLIENT_ID", raising=False)
    monkeypatch.setenv("NCP_CLOVA_CLIENT_SECRET", "이미 있음")
    f = tmp_path / ".env"
    f.write_text('# 주석\nNCP_CLOVA_CLIENT_ID="abc"\nNCP_CLOVA_CLIENT_SECRET=new\n', encoding="utf-8")
    load_env_file(f)
    import os

    assert os.environ["NCP_CLOVA_CLIENT_ID"] == "abc"
    assert os.environ["NCP_CLOVA_CLIENT_SECRET"] == "이미 있음"


# ---- Speaker -------------------------------------------------------------
def test_speaks_with_persona_voice_and_mutes():
    engine = FakeEngine()
    sp, mutes, events = make_speaker(engine)
    with sp:
        sp.say("빨간 블록 드렸습니다. 또 필요하세요?", persona="겁 많은 고양이")
        assert wait_until(lambda: mutes == [True, False])
    assert [c[1] for c in engine.calls] == ["vdain", "vdain"]
    assert len(sp.player.played) == 2
    types = [e["type"] for e in events]
    assert types == ["tts_start", "tts_end"]
    assert events[1]["interrupted"] is False


def test_stays_muted_between_queued_replies():
    sp, mutes, _ = make_speaker(player=FakePlayer(duration_s=0.05), tail_s=0.2)
    with sp:
        sp.say("첫 번째.")
        sp.say("두 번째.")
        assert wait_until(lambda: len(sp.player.played) == 2)
        assert mutes == [True]                 # 사이에 풀리지 않음
        assert wait_until(lambda: mutes == [True, False])


def test_stop_interrupts_and_drops_queue():
    player = FakePlayer(duration_s=5.0)
    sp, mutes, events = make_speaker(player=player)
    with sp:
        sp.say("길게 말하는 중입니다.")
        sp.say("이건 말하면 안 됩니다.")
        assert player.started.wait(1.0)
        t0 = time.monotonic()
        sp.stop()
        assert wait_until(lambda: mutes == [True, False])
        assert time.monotonic() - t0 < 1.0
    assert len(player.played) == 1
    assert events[-1] == {"type": "tts_end", "interrupted": True, "duration_s": events[-1]["duration_s"]}


def test_say_after_stop_still_speaks():
    sp, mutes, _ = make_speaker()
    with sp:
        sp.stop()
        sp.say("멈췄습니다.")
        assert wait_until(lambda: len(sp.player.played) == 1)


def test_empty_text_is_ignored():
    sp, mutes, _ = make_speaker()
    with sp:
        sp.say("")
        sp.say("obj_1")
        time.sleep(0.1)
    assert sp.player.played == [] and mutes == []


def test_fallback_when_primary_fails():
    primary = FakeEngine("clova", fail=TTSError("연결 실패"))
    backup = FakeEngine("sapi")
    sp, mutes, events = make_speaker(primary, backup)
    with sp:
        sp.say("첫 문장.")
        assert wait_until(lambda: mutes == [True, False])
        sp.say("두 번째 문장.")
        assert wait_until(lambda: len(sp.player.played) == 2)
    assert len(primary.calls) == 1             # 실패 후 잠시 클로바를 건너뜀
    assert len(backup.calls) == 2
    assert [e["type"] for e in events].count("tts_fallback") == 1
    assert events[1]["engine"] == "sapi"


def test_text_error_does_not_skip_primary():
    primary = FakeEngine("clova", fail=TTSError("VS10", code="VS10", status=400))
    sp, _, _ = make_speaker(primary, FakeEngine("sapi"))
    sp._synthesize("가.", Voice("nara"))
    sp._synthesize("나.", Voice("nara"))
    assert len(primary.calls) == 2


def test_error_without_fallback_reports_and_unmutes():
    sp, mutes, events = make_speaker(FakeEngine(fail=TTSError("실패")))
    with sp:
        sp.say("문장.")
        assert wait_until(lambda: any(e["type"] == "tts_error" for e in events))
    assert mutes == []                         # 소리를 안 냈으니 음소거도 안 함


def test_cache_reuses_audio(tmp_path):
    engine = FakeEngine()
    sp = Speaker(engine, None, FakePlayer(), TTSConfig(cache_dir=str(tmp_path)))
    sp._synthesize("멈췄습니다.", Voice("nara"))
    sp._synthesize("멈췄습니다.", Voice("nara"))
    sp._synthesize("멈췄습니다.", Voice("vdain"))   # 목소리가 다르면 따로
    assert len(engine.calls) == 2
    assert len(list((tmp_path / "fake").glob("*.wav"))) == 2


def test_prewarm(tmp_path):
    engine = FakeEngine()
    sp = Speaker(engine, None, FakePlayer(), TTSConfig(cache_dir=str(tmp_path)))
    assert sp.prewarm(["멈췄습니다."], personas=["툴메이트", "집사"]) == 2


def test_build_speaker_choices(monkeypatch):
    monkeypatch.delenv(tts_config.ENV_CLIENT_ID, raising=False)
    monkeypatch.delenv(tts_config.ENV_CLIENT_SECRET, raising=False)
    assert build_speaker(TTSConfig(engine="off")) is None
    with pytest.raises(TTSError):
        build_speaker(TTSConfig(engine="clova", fallback=False))
    with pytest.raises(ValueError):
        build_speaker(TTSConfig(engine="espeak"))
    sp = build_speaker(TTSConfig(engine="clova", client_id="a", client_secret="b", fallback=False),
                       player=FakePlayer())
    assert sp.engine.name == "clova" and sp.fallback is None


# ---- 명령 처리와 연결 ------------------------------------------------------
def test_runner_stop_interrupts_speech_first():
    order = []
    robot = MockRobot()
    robot.stop = lambda: order.append("robot")
    agent = CommandAgent(robot, AgentConfig(offline=True))
    replies = []
    runner = VoiceCommandRunner(agent, on_reply=replies.append, interrupt=lambda: order.append("tts"))
    runner.stop()
    assert order == ["tts", "robot"]
    assert replies[-1].text == "멈췄습니다."


def test_runner_stop_survives_interrupt_error():
    robot = MockRobot()
    stopped = []
    robot.stop = lambda: stopped.append(True)

    def boom():
        raise RuntimeError("스피커 오류")

    runner = VoiceCommandRunner(CommandAgent(robot, AgentConfig(offline=True)),
                                on_reply=lambda r: None, interrupt=boom)
    runner.stop()
    assert stopped == [True]


def test_fixed_replies_have_no_stop_words():
    """로봇이 말하는 문장에 정지어가 있으면 자기 목소리로 멈춘다."""
    from app.audio import StopWordDetector, VoiceConfig
    from app.tts import FIXED_PHRASES

    detector = StopWordDetector(VoiceConfig().stt.stop_words)
    for phrase in FIXED_PHRASES:
        assert detector.match(phrase) is None, phrase
    assert detector.match(AgentReply("멈췄습니다.", "cancelled").text) is None
