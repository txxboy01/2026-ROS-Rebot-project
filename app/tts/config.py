"""음성 안내(TTS) 모듈 설정값."""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

ENV_CLIENT_ID = "NCP_CLOVA_CLIENT_ID"
ENV_CLIENT_SECRET = "NCP_CLOVA_CLIENT_SECRET"


@dataclass
class TTSConfig:
    # auto: 클로바 키가 있으면 클로바, 없으면 Windows 기본 음성(SAPI). off: 소리 안 냄
    engine: str = "auto"          # auto | clova | sapi | off
    fallback: bool = True         # 클로바 실패 시 SAPI로 대신 말함

    # 네이버 클라우드 CLOVA Voice Premium. 키는 콘솔의 Application 등록 후 발급
    endpoint: str = "https://naveropenapi.apigw.ntruss.com/tts-premium/v1/tts"
    client_id: str | None = None      # None이면 환경변수 NCP_CLOVA_CLIENT_ID
    client_secret: str | None = None  # None이면 환경변수 NCP_CLOVA_CLIENT_SECRET
    sample_rate: int = 24000          # wav로 받는다 (8000 / 16000 / 24000 / 48000)
    timeout_s: float = 5.0            # 이보다 늦으면 실패로 보고 대체 음성으로
    retry_after_s: float = 30.0       # 클로바가 실패하면 이 시간 동안은 바로 대체 음성 사용

    # 클로바 제한: 한 번에 2,000자, 한 문장 200자. 문장 단위로 나눠 요청한다
    max_chars: int = 2000
    max_sentence_chars: int = 200

    cache_dir: str = "cache/tts"      # 같은 문장은 다시 합성하지 않는다 (비용·지연 절약)
    device: str | int | None = None   # 스피커 이름 일부 또는 번호. None이면 시스템 기본
    tail_s: float = 0.3               # 재생이 끝나고 이만큼 더 음소거 (스피커 잔향이 마이크로 들어옴)

    def credentials(self) -> tuple[str, str] | None:
        cid = self.client_id or os.environ.get(ENV_CLIENT_ID)
        secret = self.client_secret or os.environ.get(ENV_CLIENT_SECRET)
        if cid and secret:
            return cid, secret
        return None


def load_env_file(path: str | Path = ".env") -> None:
    """KEY=VALUE 형식의 .env 파일을 읽어 환경변수로 넣는다. 이미 있는 값은 덮어쓰지 않는다."""
    p = Path(path)
    if not p.is_file():
        return
    for line in p.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = value
