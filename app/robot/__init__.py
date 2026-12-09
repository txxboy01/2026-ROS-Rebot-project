"""로봇 제어 모듈: SO-101 팔로워 암을 기록·재생 동작으로 움직인다. app/agent의 RobotBackend 구현."""
from .backend import GESTURES, So101Robot, required_motions
from .config import JOINTS, RobotConfig
from .motions import Motion, play, record

__all__ = ["GESTURES", "JOINTS", "Motion", "RobotConfig", "So101Robot", "play", "record", "required_motions"]
