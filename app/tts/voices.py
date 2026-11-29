"""페르소나별 목소리. 화자 ID와 범위는 CLOVA Voice Premium 문서(2026-11-24판) 기준.

화자는 초안이다. 키를 받으면 `python -m app.tts --persona 이름 "문장"`으로 들어 보고 고른다.
"""
from __future__ import annotations

from dataclasses import dataclass

# 감정(emotion)을 지원하는 화자. 감정 강도는 nara 제외
EMOTION_SPEAKERS = {"nara", "vara", "vmikyung", "vdain", "vyuna", "vgoeun", "vdaeseong"}
EMOTION_STRENGTH_SPEAKERS = EMOTION_SPEAKERS - {"nara"}


@dataclass(frozen=True)
class Voice:
    speaker: str
    speed: int = 0      # -5(2배 빠름) ~ 10(0.5배 느림)
    pitch: int = 0      # -5(높게) ~ 5(낮게)
    alpha: int = 0      # 음색. 0보다 크면 높은 톤, 작으면 낮은 톤 (-5 ~ 5)
    volume: int = 0     # -5(0.5배) ~ 5(1.5배)
    emotion: int | None = None           # 0 중립, 1 슬픔, 2 기쁨, 3 분노
    emotion_strength: int | None = None  # 0 약하게, 1 보통, 2 강하게

    def __post_init__(self) -> None:
        _check("speed", self.speed, -5, 10)
        for name in ("pitch", "alpha", "volume"):
            _check(name, getattr(self, name), -5, 5)
        if self.emotion is not None:
            _check("emotion", self.emotion, 0, 3)
            if self.speaker not in EMOTION_SPEAKERS:
                raise ValueError(f"{self.speaker}는 감정을 지원하지 않습니다")
        if self.emotion_strength is not None:
            _check("emotion_strength", self.emotion_strength, 0, 2)
            if self.speaker not in EMOTION_STRENGTH_SPEAKERS:
                raise ValueError(f"{self.speaker}는 감정 강도를 지원하지 않습니다")

    def params(self) -> dict[str, str]:
        """클로바 요청 매개변수 (기본값인 것은 뺀다)."""
        p = {"speaker": self.speaker}
        for key, value in (("speed", self.speed), ("pitch", self.pitch),
                           ("alpha", self.alpha), ("volume", self.volume)):
            if value:
                p[key] = str(value)
        if self.emotion is not None:
            p["emotion"] = str(self.emotion)
        if self.emotion_strength is not None:
            p["emotion-strength"] = str(self.emotion_strength)
        return p

    @property
    def sapi_rate(self) -> int:
        """Windows 기본 음성 속도(-10 ~ 10)로 대략 바꾼 값. 클로바 speed는 클수록 느리다."""
        return max(-10, min(10, -self.speed))


def _check(name: str, value: int, lo: int, hi: int) -> None:
    if not lo <= value <= hi:
        raise ValueError(f"{name}={value}: {lo} ~ {hi} 범위여야 합니다")


PERSONA_VOICES: dict[str, Voice] = {
    "툴메이트": Voice("vdonghyun"),                                    # 차분한 성인 남성
    "집사": Voice("vdaeseong", speed=1, emotion=0),                     # 조금 느리고 정중하게
    "츤데레 친구": Voice("vyuna", speed=-1, emotion=2, emotion_strength=0),
    "겁 많은 고양이": Voice("vdain", speed=2, emotion=1, emotion_strength=0),
}

DEFAULT_PERSONA = "툴메이트"


def voice_for(persona: str | None) -> Voice:
    return PERSONA_VOICES.get(persona or DEFAULT_PERSONA, PERSONA_VOICES[DEFAULT_PERSONA])
