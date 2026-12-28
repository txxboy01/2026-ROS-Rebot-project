"""로봇 제어 모듈 설정값.

포트 번호는 Windows에서 꽂을 때마다 바뀔 수 있다. 비워 두면 CH343 시리얼 장치를 찾아 쓰고,
두 개가 보이면 환경변수(ROBOT_FOLLOWER_PORT, ROBOT_LEADER_PORT)나 --follower-port 옵션으로 정한다.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

MOTIONS_DIR = Path(__file__).resolve().parent / "motions"

# 캘리브레이션 때 쓴 id. 바꾸면 ~/.cache/huggingface/lerobot/calibration/ 아래 파일 이름도 같아야 한다
FOLLOWER_ID = "follower"
LEADER_ID = "leader"

JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper")


@dataclass
class RobotConfig:
    follower_port: str | None = field(default_factory=lambda: os.environ.get("ROBOT_FOLLOWER_PORT") or None)
    leader_port: str | None = field(default_factory=lambda: os.environ.get("ROBOT_LEADER_PORT") or None)
    follower_id: str = FOLLOWER_ID
    leader_id: str = LEADER_ID

    motions_dir: Path = MOTIONS_DIR
    fps: int = 30                 # 기록·재생 주기
    speed: float = 1.0            # 재생 속도 배율. 페르소나 motion_speed로 바꾼다 (0.5 느림 ~ 1.5 빠름)
    # 한 주기에 관절이 움직일 수 있는 최대 각도(도). 기록된 궤적이 현재 자세와 멀 때 급출발을 막는다
    max_step_deg: float = 4.0
    # 재생 시작 전, 현재 자세에서 궤적 첫 프레임까지 천천히 이동하는 시간(초)
    approach_s: float = 1.5

    slots: int = 3                # 공구 거치대 칸 수. app/agent/tools.py의 slot enum과 같아야 한다
    # "joint": 관절 각도 자세표(poses.py) 조합 (기본)  /  "replay": 기록한 궤적(motions/*.json) 재생
    mode: str = field(default_factory=lambda: os.environ.get("ROBOT_MODE", "joint"))
