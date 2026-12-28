"""자세표와 작업 동작 — 핵심 자세를 숫자로 정의하고 조합해서 pick / place / handover / home 을 만든다.

자세는 두 가지로 적을 수 있다.
  1) 관절 각도 (deg)            : --pose 로 팔을 손으로 옮겨 읽은 값. 지금 기본.
  2) 손끝 좌표 (x, y, z mm)     : 거치대 칸의 위치. 역기구학(kinematics.py)으로 관절각을 계산한다.
                                  --pose 가 좌표도 같이 찍어 주므로, 잰 자세의 x,y,z 를 적으면 된다.
좌표가 적힌 칸은 좌표로, 없는 칸은 관절 각도로 움직인다. 좌표 방식은 칸이 2cm 밀리면 숫자 하나만 고치면 되고,
카메라가 물체 위치를 (x, y) 로 알려주면 그대로 집을 수 있다.

관절 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper (gripper 0~100)
좌표계: 베이스 기준 mm, X 앞 / Y 왼쪽 / Z 위. pitch 90 = 집게가 수직으로 아래를 봄.
12/21 기록(home / pick_slot1 / handover.json)에서 뽑은 값으로 시작한다.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

from .arm import Arm, ArmError
from .config import JOINTS
from .motions import Frame

# ---- 집게 -----------------------------------------------------------------
# 0이 완전히 닫힘. 공구를 쥔 채 0까지 밀면 서보가 과부하(Overload)로 멈추므로 조금 덜 닫는다.
GRIP_CLOSED = 4.0
GRIP_OPEN = 35.0
GRIP_INDEX = JOINTS.index("gripper")
ARM_ONLY = tuple(j for j in JOINTS if j != "gripper")


def joints(frame: Frame) -> dict[str, float]:
    return {j: float(v) for j, v in zip(JOINTS, frame)}


@dataclass
class Slot:
    """거치대 칸 하나. xyz 가 있으면 좌표로, 없으면 above/grasp 관절각으로 움직인다."""
    above: Frame | None = None         # 칸 위 공중 (관절각)
    grasp: Frame | None = None         # 내려가 쥐는 자세 (관절각)
    xyz: tuple[float, float, float] | None = None   # 쥐는 위치의 손끝 좌표 (mm)
    pitch: float = 90.0                # 집게 기울기. 90 = 수직 아래
    roll: float = 0.0                  # 손목 회전. 공구 손잡이 방향에 맞춘다
    lift_mm: float = 60.0              # 공중 자세 = 쥐는 위치에서 이만큼 위


@dataclass
class Poses:
    """작업대 한 세팅의 자세표. 거치대·패드를 옮기면 이 숫자들을 다시 잰다."""

    home: Frame = field(default_factory=lambda: [-8.0, -39.0, 68.0, 60.5, -5.6, GRIP_CLOSED])

    # 1번 칸은 기록값. 2·3번은 1번에서 베이스 회전만 15도씩 돌린 추정값 → 실제 거치대에 맞춰 --pose 로 다시 잰다.
    slots: dict[int, Slot] = field(default_factory=lambda: {
        1: Slot(above=[-9.1, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN], grasp=[-9.2, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN]),
        2: Slot(above=[-24.0, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN], grasp=[-24.0, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN]),
        3: Slot(above=[-39.0, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN], grasp=[-39.0, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN]),
    })

    # 건네기 패드 (handover.json 19~22초 구간)
    handover: Slot = field(default_factory=lambda: Slot(
        above=[-38.6, 21.2, -46.1, 93.3, -5.1, GRIP_CLOSED],
        grasp=[-40.2, 45.4, -42.0, 95.2, -5.3, GRIP_CLOSED]))

    # 속도 (최대 속도 대비 비율 0~1). 페르소나 motion_speed 를 곱해 쓴다
    v_travel: float = 0.5      # 공중 자세 사이
    v_descend: float = 0.3     # 내려가기 / 올라오기 (책상 근처는 천천히)
    v_grip: float = 0.6
    settle: float = 0.4        # 쥔 뒤 들어 올리기 전 대기


class TaskController:
    """자세표로 pick/place/handover/home 을 수행한다. stop 이벤트가 켜지면 그 자리에서 멈춘다."""

    def __init__(self, arm: Arm, poses: Poses | None = None, speed: float = 1.0):
        self.arm = arm
        self.p = poses or Poses()
        self.speed = speed

    @property
    def stop(self) -> threading.Event:
        return self.arm.stop

    def _v(self, base: float) -> float:
        return max(0.05, min(1.0, base * self.speed))

    # ---- 자세로 가기 (관절각 또는 좌표) --------------------------------------
    def _to_above(self, s: Slot, grip: float, v: float) -> bool:
        if s.xyz:
            x, y, z = s.xyz
            return self.arm.move_to(x=x, y=y, z=z + s.lift_mm, pitch=s.pitch, roll=s.roll, speed=v, gripper=grip)
        q = joints(s.above)
        q["gripper"] = grip
        return self.arm.move_joints(q, v)

    def _to_grasp(self, s: Slot, grip: float, v: float) -> bool:
        if s.xyz:
            x, y, z = s.xyz
            return self.arm.move_to(x=x, y=y, z=z, pitch=s.pitch, roll=s.roll, speed=v, gripper=grip)
        q = joints(s.grasp)
        q["gripper"] = grip
        return self.arm.move_joints(q, v)

    # ---- 작업 ----------------------------------------------------------------
    def home(self) -> bool:
        q = joints(self.p.home)
        q.pop("gripper")          # 집게는 그대로 (쥔 물체를 떨어뜨리지 않게)
        return self.arm.move_joints(q, self._v(self.p.v_travel))

    def pick(self, slot: int) -> bool:
        """칸 위로 → 집게 열기 → 내려가기 → 닫기 → 잠깐 대기 → 들어 올리기. 끝: 칸 위 공중, 쥔 상태."""
        s = self.p.slots[slot]
        return all(step() for step in (
            lambda: self._to_above(s, GRIP_OPEN, self._v(self.p.v_travel)),
            lambda: self._to_grasp(s, GRIP_OPEN, self._v(self.p.v_descend)),
            lambda: self.arm.gripper(GRIP_CLOSED, self._v(self.p.v_grip)),
            lambda: self.arm.wait(self.p.settle),
            lambda: self._to_above(s, GRIP_CLOSED, self._v(self.p.v_descend)),
        ))

    def place(self, slot: int) -> bool:
        """쥔 채 칸 위로 → 내려가기 → 집게 열기 → 올라오기."""
        s = self.p.slots[slot]
        return self._put(s)

    def handover(self) -> bool:
        """쥔 채 건네기 패드 위로 → 내려놓기 → 집게 열기 → 올라오기."""
        return self._put(self.p.handover)

    def _put(self, s: Slot) -> bool:
        return all(step() for step in (
            lambda: self._to_above(s, GRIP_CLOSED, self._v(self.p.v_travel)),
            lambda: self._to_grasp(s, GRIP_CLOSED, self._v(self.p.v_descend)),
            lambda: self.arm.gripper(GRIP_OPEN, self._v(self.p.v_grip)),
            lambda: self._to_above(s, GRIP_OPEN, self._v(self.p.v_descend)),
        ))

    def pick_at(self, x: float, y: float, z: float, roll: float = 0.0, lift_mm: float = 60.0) -> bool:
        """임의 좌표에서 집기. 카메라가 물체 위치를 알려줄 때 쓴다."""
        s = Slot(xyz=(x, y, z), roll=roll, lift_mm=lift_mm)
        return all(step() for step in (
            lambda: self._to_above(s, GRIP_OPEN, self._v(self.p.v_travel)),
            lambda: self._to_grasp(s, GRIP_OPEN, self._v(self.p.v_descend)),
            lambda: self.arm.gripper(GRIP_CLOSED, self._v(self.p.v_grip)),
            lambda: self.arm.wait(self.p.settle),
            lambda: self._to_above(s, GRIP_CLOSED, self._v(self.p.v_descend)),
        ))


__all__ = ["ARM_ONLY", "ArmError", "GRIP_CLOSED", "GRIP_OPEN", "Poses", "Slot", "TaskController", "joints"]
