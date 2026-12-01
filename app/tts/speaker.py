"""음성 안내: 문장을 받아 합성하고 스피커로 말한다.

    speaker = build_speaker(TTSConfig(), on_mute=listener.set_muted)
    speaker.start()
    speaker.say("빨간 블록 드렸습니다.", persona="툴메이트")   # 바로 돌아온다
    speaker.stop()                                               # 정지어: 말하던 것 끊기

- 말하는 동안 on_mute(True)를 불러 음성 입력이 로봇 자기 목소리를 명령으로 받지 않게 한다.
  정지어는 음소거 중에도 계속 듣는다(app/audio). 재생이 끝나면 tail_s 뒤에 on_mute(False).
- 문장 단위로 나눠 합성한다. 첫 문장을 재생하는 동안 다음 문장을 합성해 첫 소리까지 시간을 줄인다.
- 한 번 합성한 문장은 cache_dir에 저장해 두고 다시 쓴다.
- 클로바가 실패하면(네트워크, 시간 초과, 키 오류) Windows 기본 음성으로 대신 말하고,
  retry_after_s 동안은 클로바를 건너뛴다.
"""
from __future__ import annotations

import hashlib
import logging
import os
import queue
import threading
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Callable, Iterable

from .config import TTSConfig
from .engines import Audio, ClovaEngine, SapiEngine, TTSEngine, TTSError, decode_wav, encode_wav
from .player import Player, SoundDevicePlayer
from .text import clean, split_sentences
from .voices import PERSONA_VOICES, Voice, voice_for

log = logging.getLogger(__name__)

EventSink = Callable[[dict], None]

_CLOSE = object()

# 자주 나오는 고정 문구. 시작할 때 미리 합성해 두면 바로 말한다 (prewarm)
FIXED_PHRASES = (
    "멈췄습니다.",
    "잘 못 들었어요. 다시 말씀해 주세요.",
    "처리 중 오류가 났어요. 다시 말씀해 주세요.",
    "지금은 간단한 명령만 알아들을 수 있어요.",
)


class Speaker:
    def __init__(
        self,
        engine: TTSEngine,
        fallback: TTSEngine | None = None,
        player: Player | None = None,
        cfg: TTSConfig | None = None,
        on_mute: Callable[[bool], None] | None = None,
        on_event: EventSink | None = None,
        use_cache: bool = True,
    ):
        self.cfg = cfg or TTSConfig()
        self.engine = engine
        self.fallback = fallback
        self.player = player or SoundDevicePlayer(self.cfg.device)
        self.on_mute = on_mute
        self.on_event = on_event or (lambda e: None)
        self.cache_dir = Path(self.cfg.cache_dir) if use_cache else None
        self._queue: queue.Queue = queue.Queue()
        self._lock = threading.Lock()
        self._gen = 0                       # stop()마다 1씩. 그 전에 받은 문장은 버린다
        self._engine_down_until = 0.0
        self._speaking = False
        self._worker: threading.Thread | None = None
        self._pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="tts-synth")

    # ---- 수명 주기 -------------------------------------------------------
    def start(self) -> None:
        self._worker = threading.Thread(target=self._run, name="tts-speaker", daemon=True)
        self._worker.start()

    def close(self) -> None:
        self.stop()
        self._queue.put(_CLOSE)
        if self._worker is not None:
            self._worker.join(timeout=5)
            self._worker = None
        self._pool.shutdown(wait=False, cancel_futures=True)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    # ---- 제어 ------------------------------------------------------------
    def say(self, text: str, persona: str | None = None, voice: Voice | None = None) -> None:
        """말할 문장을 대기열에 넣고 바로 돌아온다. 앞 문장이 끝나면 이어서 말한다."""
        text = clean(text or "")
        if not text:
            return
        with self._lock:
            self._queue.put((self._gen, text, voice or voice_for(persona)))

    def stop(self) -> None:
        """말하던 것을 바로 끊고, 아직 말하지 않은 문장은 버린다."""
        with self._lock:
            self._gen += 1
            closing = False
            while True:
                try:
                    item = self._queue.get_nowait()
                except queue.Empty:
                    break
                closing = closing or item is _CLOSE
            if closing:
                self._queue.put(_CLOSE)
        self.player.stop()

    @property
    def speaking(self) -> bool:
        return self._speaking

    def prewarm(self, phrases: Iterable[str] = FIXED_PHRASES, personas: Iterable[str] | None = None) -> int:
        """고정 문구를 미리 합성해 캐시에 넣는다. 성공한 개수를 돌려준다."""
        n = 0
        for persona in personas or PERSONA_VOICES:
            voice = voice_for(persona)
            for p in phrases:
                for sentence in split_sentences(clean(p), self.cfg.max_sentence_chars):
                    try:
                        self._synthesize(sentence, voice)
                        n += 1
                    except TTSError as e:
                        log.warning("미리 합성 실패 (%s): %s", sentence, e)
        return n

    # ---- 처리 ------------------------------------------------------------
    def _run(self) -> None:
        muted = False
        while True:
            try:
                item = self._queue.get(timeout=self.cfg.tail_s if muted else None)
            except queue.Empty:            # 잔향 시간까지 새 문장이 없으면 음소거 해제
                self._set_mute(False)
                muted = False
                continue
            if item is _CLOSE:
                if muted:
                    self._set_mute(False)
                return
            gen, text, voice = item
            if gen != self._gen:
                continue
            try:
                muted = self._speak(gen, text, voice, muted) or muted
            except Exception:  # noqa: BLE001 - 스레드가 죽지 않게
                log.exception("음성 안내 실패")
            finally:
                self._speaking = False

    def _speak(self, gen: int, text: str, voice: Voice, already_muted: bool = False) -> bool:
        """문장을 말한다. 소리를 냈으면(음소거가 켜져 있으면) True."""
        t0 = time.monotonic()
        sentences = split_sentences(text, self.cfg.max_sentence_chars)
        futures: list[Future] = [self._pool.submit(self._synthesize, s, voice) for s in sentences]
        started = False
        played_all = True
        engine_used = None
        try:
            for i, fut in enumerate(futures):
                try:
                    audio, engine_used = fut.result()
                except TTSError as e:
                    log.warning("음성 합성 실패: %s", e)
                    self.on_event({"type": "tts_error", "text": sentences[i], "message": str(e)})
                    played_all = False
                    break
                if gen != self._gen:
                    played_all = False
                    break
                if not started:
                    if not already_muted:
                        self._set_mute(True)
                    started = True
                    self._speaking = True
                    self.on_event({"type": "tts_start", "text": text, "engine": engine_used,
                                   "voice": voice.speaker, "latency_s": round(time.monotonic() - t0, 3)})
                if not self.player.play(audio) or gen != self._gen:
                    played_all = False
                    break
        finally:
            for fut in futures:
                fut.cancel()
        if started:
            self.on_event({"type": "tts_end", "interrupted": not played_all,
                           "duration_s": round(time.monotonic() - t0, 3)})
        return started

    def _synthesize(self, text: str, voice: Voice) -> tuple[Audio, str]:
        if time.monotonic() >= self._engine_down_until or self.fallback is None:
            try:
                return self._cached(self.engine, text, voice), self.engine.name
            except TTSError as e:
                if self.fallback is None:
                    raise
                if _engine_unavailable(e):
                    self._engine_down_until = time.monotonic() + self.cfg.retry_after_s
                self.on_event({"type": "tts_fallback", "engine": self.fallback.name, "error": str(e)})
                log.warning("%s 실패, %s로 대신 말함: %s", self.engine.name, self.fallback.name, e)
        return self._cached(self.fallback, text, voice), self.fallback.name

    def _cached(self, engine: TTSEngine, text: str, voice: Voice) -> Audio:
        path = self._cache_path(engine, text, voice)
        if path is not None and path.is_file():
            try:
                return decode_wav(path.read_bytes())
            except TTSError:
                path.unlink(missing_ok=True)
        audio = engine.synthesize(text, voice)
        if path is not None:
            try:
                path.parent.mkdir(parents=True, exist_ok=True)
                tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
                tmp.write_bytes(encode_wav(audio))
                os.replace(tmp, path)
            except OSError as e:
                log.warning("음성 캐시 저장 실패: %s", e)
        return audio

    def _cache_path(self, engine: TTSEngine, text: str, voice: Voice) -> Path | None:
        if self.cache_dir is None:
            return None
        params = sorted(voice.params().items())
        key = hashlib.sha1(f"{engine.name}|{params}|{self.cfg.sample_rate}|{text}".encode("utf-8")).hexdigest()
        return self.cache_dir / engine.name / f"{key}.wav"

    def _set_mute(self, muted: bool) -> None:
        if self.on_mute is None:
            return
        try:
            self.on_mute(muted)
        except Exception:  # noqa: BLE001
            log.exception("음소거 전환 실패")


def _engine_unavailable(e: TTSError) -> bool:
    """잠깐 기다려도 안 될 오류인가 (네트워크, 서버, 키). 문장 문제(VS10 등)는 아니다."""
    return e.status is None or e.status >= 500 or e.status in (401, 403, 429)


def build_speaker(
    cfg: TTSConfig | None = None,
    on_mute: Callable[[bool], None] | None = None,
    on_event: EventSink | None = None,
    player: Player | None = None,
) -> Speaker | None:
    """설정대로 엔진을 골라 Speaker를 만든다. engine="off"면 None."""
    cfg = cfg or TTSConfig()
    choice = cfg.engine
    if choice == "off":
        return None
    if choice not in ("auto", "clova", "sapi"):
        raise ValueError(f"모르는 TTS 엔진: {choice} (auto | clova | sapi | off)")

    def sapi() -> SapiEngine | None:
        try:
            return SapiEngine(cfg.sample_rate)
        except TTSError as e:
            log.warning("%s", e)
            return None

    if choice == "sapi" or (choice == "auto" and cfg.credentials() is None):
        engine = sapi()
        if engine is None:
            return None
        if choice == "auto":
            log.warning("클로바 키가 없어 Windows 기본 음성으로 말합니다")
        return Speaker(engine, None, player, cfg, on_mute, on_event)

    engine = ClovaEngine(cfg)          # 키가 없으면 여기서 TTSError
    fallback = sapi() if cfg.fallback else None
    return Speaker(engine, fallback, player, cfg, on_mute, on_event)
