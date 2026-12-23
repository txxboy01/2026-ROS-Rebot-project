"""팔 하나를 움직이는 계층: 관절 이동(MoveJ), 좌표 이동(MoveL), 집게.

poses.py(어떤 자세로 갈지)와 LeRobot 모터 버스 사이에 있다. 궤적은 motion.py(5차 다항식·직선 경로),
좌표 변환은 kinematics.py(FK/IK)를 쓴다. 둘 다 담당자 참고 구현(stresszero/so101-robot-control)에서 가져왔다.

    arm = Arm(follower, stop=stop_event)
    arm.move_joints({"shoulder_lift": -39, ...}, speed=0.5)      # MoveJ: 관절 공간, 부드러운 가감속
    arm.move_to(x=250, y=0, z=40, pitch=90, speed=0.3)           # MoveL: 손끝 직선, 역기구학
    arm.gripper(35)                                              # 열림 정도 0~100
    arm.pose()                                                   # 현재 손끝 (x, y, z, pitch, roll) mm/deg

좌표계: 베이스 기준 mm. X 앞, Y 왼쪽, Z 위. pitch 0 = 수평 전방, 90 = 수직 아래.
팔을 앞으로 수평하게 뻗으면 X≈390, Z≈226 이어야 한다. 일정하게 어긋나면 kinematics.json 의
joint_offsets_deg 로 보정한다.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

from .config import JOINTS
from .kinematics import ARM_JOINTS, KinematicsSettings, SO101Kinematics
from .motion import JointPathSegment, JointSegment, LinearPlanner, PlanningError, plan_joint_segment
from .motions import Follower

log = logging.getLogger(__name__)

KINEMATICS_FILE = Path(__file__).resolve().parent / "kinematics.json"
MAX_JOINT_SPEED = 90.0      # deg/s, speed=1.0 일 때
MAX_GRIPPER_SPEED = 120.0   # %/s
MIN_SEGMENT_S = 0.3
LIMIT_MARGIN_DEG = 2.0


class ArmError(RuntimeError):
    """움직이지 못한 이유. 사용자(LLM)에게 그대로 전달할 수 있는 문장."""


class Arm:
    def __init__(self, follower: Follower, stop: threading.Event | None = None, fps: int = 30,
                 kinematics: SO101Kinematics | None = None):
        self.f = follower
        self.stop = stop or threading.Event()
        self.fps = fps
        self.kin = kinematics or SO101Kinematics(KinematicsSettings.load(KINEMATICS_FILE))
        self.max_speeds = {j: (MAX_GRIPPER_SPEED if j == "gripper" else MAX_JOINT_SPEED) for j in JOINTS}
        self.planner = LinearPlanner(self.kin, self.max_speeds, MIN_SEGMENT_S)

    # ---- 읽기 ------------------------------------------------------------
    def read(self) -> dict[str, float]:
        obs = self.f.get_observation()
        return {j: float(obs[f"{j}.pos"]) for j in JOINTS}

    def pose(self) -> dict[str, float]:
        return self.kin.pose(self.read())

    def apply_calibration_limits(self, bus) -> None:
        """LeRobot 캘리브레이션 범위를 IK 관절 한계로 쓴다 (여유 2도). 실제 로봇에서 connect 뒤 한 번."""
        limits = {}
        for j in ARM_JOINTS:
            cal = bus.calibration[j]
            half = (cal.range_max - cal.range_min) * 180 / 4095
            limits[j] = (-half + LIMIT_MARGIN_DEG, half - LIMIT_MARGIN_DEG)
        self.kin.set_joint_limits(limits)

    # ---- 실행 ------------------------------------------------------------
    def _send(self, q: dict[str, float]) -> None:
        self.f.send_action({f"{j}.pos": float(v) for j, v in q.items()})

    def _run(self, seg: JointSegment | JointPathSegment) -> bool:
        """세그먼트를 fps 주기로 따라간다. 정지 이벤트가 켜지면 그 자리에 멈추고 False."""
        period = 1.0 / self.fps
        t0 = time.perf_counter()
        while True:
            if self.stop.is_set():
                self.hold()
                return False
            t = time.perf_counter() - t0
            self._send(seg.sample(min(t, seg.duration)))
            if t >= seg.duration:
                return True
            time.sleep(period)

    def hold(self) -> None:
        """현재 자세를 목표로 다시 보내 그 자리에 고정 (집게는 그대로)."""
        cur = self.read()
        self._send({j: cur[j] for j in ARM_JOINTS})

    # ---- 이동 ------------------------------------------------------------
    def move_joints(self, target: dict[str, float], speed: float = 0.5) -> bool:
        """MoveJ. target 에 없는 관절은 현재 값 유지. speed 는 최대 속도 대비 비율 (0~1)."""
        cur = self.read()
        end = {**cur, **{k: float(v) for k, v in target.items()}}
        seg = plan_joint_segment(cur, end, self.max_speeds, speed, MIN_SEGMENT_S)
        return self._run(seg)

    def move_to(self, x: float | None = None, y: float | None = None, z: float | None = None,
                pitch: float | None = None, roll: float | None = None,
                speed: float = 0.3, gripper: float | None = None) -> bool:
        """MoveL. 손끝을 직선으로 (x, y, z, pitch, roll) 로. 지정 안 한 항목은 현재 값 유지.
        경로를 미리 역기구학으로 풀어 닿지 않거나 너무 낮으면 ArmError 로 거부한다."""
        cur = self.read()
        target = {k: v for k, v in dict(x=x, y=y, z=z, pitch=pitch, roll=roll).items() if v is not None}
        try:
            seg = self.planner.plan_to_pose(cur, target, speed, gripper_end=gripper)
        except PlanningError as e:
            raise ArmError(str(e)) from e
        return self._run(seg)

    def gripper(self, value: float, speed: float = 0.6) -> bool:
        return self.move_joints({"gripper": float(value)}, speed)

    def wait(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop.is_set():
                return False
            time.sleep(0.02)
        return True


# ---- LeRobot 연결 (참고 구현의 안전 절차) ----------------------------------------

def connect_follower(port: str, robot_id: str = "follower"):
    """SO101Follower 를 대화형 캘리브레이션 프롬프트 없이 연결한다.

    LeRobot 의 connect() 는 모터와 파일의 캘리브레이션이 다르면 input() 을 띄워 멈춘다. 여기서는 파일 값을
    모터에 쓰고, 토크를 켜기 전에 '목표 = 현재 위치'를 먼저 써서 팔이 튀지 않게 한다 (STS3215 는
    Goal_Position 을 쓰는 순간 토크가 켜진다).
    """
    from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

    robot = SO101Follower(SO101FollowerConfig(port=port, id=robot_id, use_degrees=True))
    if not robot.calibration:
        raise ArmError(f"캘리브레이션 파일이 없습니다: {robot.calibration_fpath}\n"
                       f"먼저: lerobot-calibrate --robot.type=so101_follower --robot.port={port} --robot.id={robot_id}")
    bus = robot.bus
    bus.connect()
    try:
        if not bus.is_calibrated:
            log.info("모터의 캘리브레이션 값이 파일과 달라 파일 값을 기록합니다.")
            bus.disable_torque()
            bus.write_calibration(robot.calibration)
        present = bus.sync_read("Present_Position", num_retry=2)
        bus.sync_write("Goal_Position", present)
        robot.configure()                      # PID·그리퍼 보호 설정, 끝나면 토크 켜짐
        present = bus.sync_read("Present_Position", num_retry=2)
        bus.sync_write("Goal_Position", present)
    except Exception:
        try:
            bus.disconnect(disable_torque=False)
        except Exception:   # noqa: BLE001
            pass
        raise
    return robot
