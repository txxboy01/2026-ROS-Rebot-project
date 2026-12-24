"""실행기(app.agent / app.realtime / app.web)가 쓰는 로봇 선택기.

    --robot mock    가짜 작업대 (기본). 모터 없이 흐름만 확인
    --robot so101   실제 SO-101. 포트는 --follower-port COM4 또는 환경변수 ROBOT_FOLLOWER_PORT,
                    로봇 포트가 하나만 보이면 자동

    p.add_argument(...); add_robot_args(p)
    robot = make_robot(args, caps)
"""
from __future__ import annotations

import argparse


def add_robot_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("로봇")
    g.add_argument("--robot", default="mock", choices=["mock", "so101"], help="mock: 가짜 작업대 (기본) / so101: 실제 로봇")
    g.add_argument("--follower-port", help="(so101) 팔로워 COM 포트. 비우면 자동 탐색")
    g.add_argument("--robot-mode", choices=["joint", "replay"], help="(so101) 동작 방식 (기본 joint)")
    g.add_argument("--robot-speed", type=float, default=1.0, help="(so101) 속도 배율")


def make_robot(args, caps: set[str], step_s: float | None = None):
    """args.robot 에 따라 MockRobot 또는 So101Robot. so101 은 연결까지 마치고 돌려준다."""
    if getattr(args, "robot", "mock") != "so101":
        from app.agent.robot import MockRobot

        return MockRobot(capabilities=caps, step_s=step_s) if step_s is not None else MockRobot(capabilities=caps)

    from .backend import So101Robot
    from .config import RobotConfig
    from .ports import describe_ports, pick_ports

    cfg = RobotConfig(speed=getattr(args, "robot_speed", 1.0) or 1.0)
    if getattr(args, "robot_mode", None):
        cfg.mode = args.robot_mode
    if getattr(args, "follower_port", None):
        cfg.follower_port = args.follower_port
    cfg.follower_port, _ = pick_ports(cfg.follower_port, None)
    if not cfg.follower_port:
        raise SystemExit("팔로워 포트를 정하지 못했습니다. --follower-port COM4\n" + describe_ports())
    robot = So101Robot(cfg)
    robot.connect()
    # 실제 로봇은 카메라 인식이 아직 없다. 요청된 능력 중 지원하는 것만 남긴다
    robot.capabilities = {c for c in caps if c in {"gripper"}} or {"gripper"}
    print(f"실제 로봇 SO-101: {cfg.follower_port}, 모드 {cfg.mode}, 능력 {sorted(robot.capabilities)}")
    return robot
