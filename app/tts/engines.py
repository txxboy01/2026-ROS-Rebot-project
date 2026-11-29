"""문장 → 소리 데이터. 클로바(기본)와 Windows 기본 음성(대체)."""
from __future__ import annotations

import base64
import io
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Protocol

import numpy as np

from .config import TTSConfig
from .voices import Voice


@dataclass
class Audio:
    samples: np.ndarray   # float32, 모노, -1 ~ 1
    sample_rate: int

    @property
    def duration_s(self) -> float:
        return len(self.samples) / self.sample_rate


class TTSError(Exception):
    def __init__(self, message: str, code: str | None = None, status: int | None = None):
        super().__init__(message)
        self.code = code        # 클로바 오류 코드 (VS05 등)
        self.status = status    # HTTP 상태


class TTSEngine(Protocol):
    name: str

    def synthesize(self, text: str, voice: Voice) -> Audio: ...


# ---- wav ----------------------------------------------------------------
def decode_wav(data: bytes) -> Audio:
    try:
        with wave.open(io.BytesIO(data)) as w:
            if w.getsampwidth() != 2:
                raise TTSError(f"지원하지 않는 wav 형식 (샘플 {w.getsampwidth() * 8}비트)")
            channels = w.getnchannels()
            rate = w.getframerate()
            pcm = np.frombuffer(w.readframes(w.getnframes()), dtype="<i2")
    except (wave.Error, EOFError) as e:
        raise TTSError(f"wav를 읽을 수 없음: {e}") from e
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)
    return Audio((pcm.astype(np.float32) / 32768.0), rate)


def encode_wav(audio: Audio) -> bytes:
    pcm = (np.clip(audio.samples, -1.0, 1.0) * 32767).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(audio.sample_rate)
        w.writeframes(pcm.tobytes())
    return buf.getvalue()


# ---- 클로바 --------------------------------------------------------------
_VS_CODE = re.compile(r"VS\d{2}")

# 클로바 오류 코드 → 원인 (네이버 클라우드 CLOVA Voice 문서)
CLOVA_ERRORS = {
    "VS01": "speaker 없음", "VS02": "지원하지 않는 화자", "VS04": "speed 범위 밖",
    "VS05": "text 없음", "VS06": "text가 너무 김", "VS07": "volume 범위 밖",
    "VS08": "pitch 범위 밖", "VS09": "alpha 범위 밖", "VS10": "합성할 수 없는 문장",
    "VS11": "지원하지 않는 형식", "VS14": "emotion 값 오류", "VS18": "한 문장이 200자를 넘음",
    "VS19": "emotion-strength 값 오류", "VS26": "합성 실패", "VS99": "클로바 서버 오류",
}


class ClovaEngine:
    """CLOVA Voice Premium. POST form → wav 바이너리."""

    name = "clova"

    def __init__(self, cfg: TTSConfig, opener: Callable | None = None):
        creds = cfg.credentials()
        if creds is None:
            raise TTSError("클로바 키가 없습니다. 환경변수 NCP_CLOVA_CLIENT_ID / NCP_CLOVA_CLIENT_SECRET "
                           "또는 .env 파일에 넣어 주세요.")
        self.cfg = cfg
        self._client_id, self._secret = creds
        self._open = opener or urllib.request.urlopen

    def build_request(self, text: str, voice: Voice) -> urllib.request.Request:
        form = {**voice.params(), "text": text, "format": "wav",
                "sampling-rate": str(self.cfg.sample_rate)}
        return urllib.request.Request(
            self.cfg.endpoint,
            data=urllib.parse.urlencode(form).encode("utf-8"),
            headers={
                "X-NCP-APIGW-API-KEY-ID": self._client_id,
                "X-NCP-APIGW-API-KEY": self._secret,
                "Content-Type": "application/x-www-form-urlencoded",
            },
            method="POST",
        )

    def synthesize(self, text: str, voice: Voice) -> Audio:
        req = self.build_request(text, voice)
        try:
            with self._open(req, timeout=self.cfg.timeout_s) as resp:
                body = resp.read()
        except urllib.error.HTTPError as e:
            raise _clova_http_error(e) from e
        except (urllib.error.URLError, TimeoutError, OSError) as e:
            raise TTSError(f"클로바 연결 실패: {getattr(e, 'reason', e)}") from e
        return decode_wav(body)


def _clova_http_error(e: urllib.error.HTTPError) -> TTSError:
    try:
        body = e.read().decode("utf-8", "replace")
    except Exception:  # noqa: BLE001
        body = ""
    m = _VS_CODE.search(body)
    code = m.group(0) if m else None
    if code:
        reason = CLOVA_ERRORS.get(code, body[:200])
    elif e.code == 401:
        reason = "키가 틀렸거나 만료됨"
    elif e.code == 429:
        reason = "사용량 초과 또는 콘솔에서 CLOVA Voice가 선택되지 않음"
    else:
        reason = body[:200] or e.reason
    return TTSError(f"클로바 오류 {e.code}{f' {code}' if code else ''}: {reason}", code=code, status=e.code)


# ---- Windows 기본 음성 (대체) -------------------------------------------
_SAPI_SCRIPT = r"""
$ErrorActionPreference = 'Stop'
[Console]::InputEncoding = [Text.Encoding]::UTF8
Add-Type -AssemblyName System.Speech
$text = [Console]::In.ReadToEnd()
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
$v = $s.GetInstalledVoices() | Where-Object { $_.VoiceInfo.Culture.Name -eq 'ko-KR' } | Select-Object -First 1
if (-not $v) { exit 3 }
$s.SelectVoice($v.VoiceInfo.Name)
$s.Rate = __RATE__
$fmt = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(__SR__, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToWaveFile('__PATH__', $fmt)
$s.Speak($text)
$s.Dispose()
"""


class SapiEngine:
    """Windows 내장 한국어 음성(Microsoft Heami). 인터넷·키 없이 동작. 품질은 클로바보다 낮다.

    PowerShell을 띄우므로 문장마다 1초 안팎 걸린다. 자주 쓰는 문장은 캐시로 보완.
    """

    name = "sapi"

    def __init__(self, sample_rate: int = 24000, timeout_s: float = 15.0):
        if sys.platform != "win32":
            raise TTSError("Windows 기본 음성은 Windows에서만 쓸 수 있습니다")
        self.sample_rate = sample_rate
        self.timeout_s = timeout_s

    def synthesize(self, text: str, voice: Voice) -> Audio:
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "out.wav"
            script = (_SAPI_SCRIPT.replace("__RATE__", str(voice.sapi_rate))
                      .replace("__SR__", str(self.sample_rate))
                      .replace("__PATH__", str(path).replace("'", "''")))
            encoded = base64.b64encode(script.encode("utf-16-le")).decode("ascii")
            try:
                r = subprocess.run(
                    ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
                    input=text.encode("utf-8"), capture_output=True, timeout=self.timeout_s,
                    creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                )
            except (OSError, subprocess.TimeoutExpired) as e:
                raise TTSError(f"Windows 음성 실행 실패: {e}") from e
            if r.returncode == 3:
                raise TTSError("Windows에 한국어 음성이 설치돼 있지 않습니다 (설정 > 시간 및 언어 > 음성)")
            if r.returncode != 0 or not path.exists():
                raise TTSError(f"Windows 음성 합성 실패: {r.stderr.decode('utf-8', 'replace')[:200]}")
            return decode_wav(path.read_bytes())
