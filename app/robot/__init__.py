"""로봇 제어 모듈: SO-101 팔로워 암. app/agent의 RobotBackend 구현.

- backend.So101Robot   도구(pick_from_slot / go_home / gesture) → 동작
- poses.Poses          자세표 (관절각 또는 손끝 좌표)
- arm.Arm              MoveJ / MoveL / 집게 (kinematics.py, motion.py 사용)
- motions              리더 암 기록·재생 (몸짓용)
"""
from .arm import Arm, ArmError
from .backend import GESTURES, So101Robot, required_motions
from .config import JOINTS, RobotConfig
from .kinematics import SO101Kinematics
from .motions import Motion, play, record
from .poses import GRIP_CLOSED, GRIP_OPEN, Poses, Slot, TaskController

__all__ = ["Arm", "ArmError", "GESTURES", "GRIP_CLOSED", "GRIP_OPEN", "JOINTS", "Motion", "Poses",
           "RobotConfig", "SO101Kinematics", "Slot", "So101Robot", "TaskController", "play", "record",
           "required_motions"]
