"""음성 안내 모듈: 문장 → 클로바 보이스(대체: Windows 기본 음성) → 스피커."""
from .config import TTSConfig, load_env_file
from .engines import Audio, ClovaEngine, SapiEngine, TTSError
from .speaker import FIXED_PHRASES, Speaker, build_speaker
from .voices import PERSONA_VOICES, Voice, voice_for

__all__ = [
    "Audio",
    "ClovaEngine",
    "FIXED_PHRASES",
    "PERSONA_VOICES",
    "SapiEngine",
    "Speaker",
    "TTSConfig",
    "TTSError",
    "Voice",
    "build_speaker",
    "load_env_file",
    "voice_for",
]
