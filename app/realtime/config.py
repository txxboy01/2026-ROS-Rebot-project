"""OpenAI Realtime 음성 대화 모듈 설정값.

API 형식은 OpenAI Realtime API 문서(2026-12-08 확인) 기준이다.
- /v1/audio/speech의 tts-1, gpt-4o-mini-tts는 2027-01-06 종료 → 후속이 gpt-realtime-2.1-mini
- 세션 하나는 최대 60분. 끊기면 자동으로 다시 연결한다(대화 기억은 새로 시작)
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field

ENV_API_KEY = "OPENAI_API_KEY"

# Realtime API의 PCM 입출력은 24 kHz만 지원한다
SAMPLE_RATE = 24000


@dataclass
class RealtimeConfig:
    model: str = "gpt-realtime-2.1-mini"     # 더 정확해야 하면 gpt-realtime-2.1 (약 3~4배 비쌈)
    url: str = "wss://api.openai.com/v1/realtime"
    api_key: str | None = None               # None이면 환경변수 OPENAI_API_KEY
    connect_timeout_s: float = 10.0

    # 목소리는 세션에서 한 번 소리를 낸 뒤에는 바꿀 수 없다. 페르소나는 말투(지시문)로만 바꾼다
    voice: str = "marin"                     # OpenAI 권장: marin, cedar
    speed: float = 1.0                       # 0.25 ~ 1.5

    # 사용자 말을 글자로도 받는다(화면 표시, 로그, 정지어 보조 감지). None이면 끔
    transcribe_model: str | None = "gpt-transcribe"
    language: str = "ko"
    transcribe_prompt: str = "작업대 위의 빨간 블록, 파란 블록, 드라이버를 다루는 로봇팔과의 대화입니다."

    # 말이 끝났는지는 서버가 판단한다.
    # semantic_vad: 문장이 끝났는지를 본다. server_vad: 침묵 시간만 본다.
    # 실측(2026-12-08): "파란 블록을 … 3번 칸에 놔 줘"(0.9초 쉼)를 server_vad는 둘로 잘라
    # 앞부분만 듣고 블록을 건네 버렸고, semantic_vad는 한 문장으로 받아 3번 칸에 놓았다.
    # 쉬지 않고 말한 명령의 첫 응답 시간은 둘 다 약 1초로 같았다.
    turn_detection: str = "semantic_vad"     # semantic_vad | server_vad
    vad_threshold: float = 0.5               # 이하 셋은 server_vad일 때만 씀
    silence_ms: int = 500
    prefix_padding_ms: int = 300
    # 스피커폰처럼 마이크가 입에서 떨어져 있으면 far_field, 헤드셋이면 near_field. None이면 끔
    noise_reduction: str | None = "far_field"

    max_tool_calls: int = 5                  # 발화 한 번에 도구 호출 상한 (설계서 5.2)
    # 정지어 직후 이 시간 동안은 마이크 소리를 보내지 않고, 이때 시작된 응답은 취소한다.
    # "멈춰"라는 말 자체가 새 명령으로 처리되는 것을 막는다
    stop_hold_s: float = 1.5
    tail_s: float = 0.3                      # 로봇 말이 끝나고 이만큼 더 마이크를 막음 (스피커 잔향)
    send_chunk_ms: int = 100                 # 마이크 소리를 이만큼씩 모아서 보낸다
    reconnect_delays_s: tuple[float, ...] = (1.0, 2.0, 5.0, 10.0)

    persona: str = "툴메이트"
    stop_words: tuple[str, ...] = field(default=("멈춰", "멈춰요", "멈춰라", "정지", "스톱", "스탑", "그만"))

    def key(self) -> str | None:
        return self.api_key or os.environ.get(ENV_API_KEY) or None
