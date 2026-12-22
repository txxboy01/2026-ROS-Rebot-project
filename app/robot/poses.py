"""관절 각도(모터값) 기반 동작 — 핵심 자세를 숫자로 정의하고 조합해서 움직인다.

기록·재생(motions.py)과 달리 시연 녹화가 필요 없다. 칸마다 자세 한 세트만 적으면 pick/place가 되고,
거치대가 조금 밀리면 숫자만 고친다. 몸짓처럼 사람 손맛이 필요한 동작만 기록·재생으로 남긴다.

자세값은 12/21 기록(home / pick_slot1 / handover.json)에서 뽑았다. 자세를 새로 재려면
    python -m app.robot --pose            # 팔로워를 손으로 옮긴 뒤 현재 관절값 출력 (토크 꺼짐)
관절 순서: shoulder_pan, shoulder_lift, elbow_flex, wrist_flex, wrist_roll, gripper (단위 도, gripper 0~100)
"""
from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field

from .config import JOINTS
from .motions import Follower, Frame, move_to, observe

# ---- 집게 -----------------------------------------------------------------
# 0이 완전히 닫힘. 공구를 쥔 채 0까지 밀면 서보가 과부하(Overload)로 멈추므로 조금 덜 닫는다.
GRIP_CLOSED = 4.0
GRIP_OPEN = 35.0
GRIP_INDEX = JOINTS.index("gripper")


@dataclass
class Poses:
    """작업대 한 세팅의 자세표. 거치대·패드를 옮기면 이 숫자들을 다시 잰다."""

    home: Frame = field(default_factory=lambda: [-8.0, -39.0, 68.0, 60.5, -5.6, GRIP_CLOSED])

    # 칸 위 공중 자세(above)와 내려가 쥐는 자세(grasp). 칸은 베이스 회전(shoulder_pan)만 다르다고 가정하고
    # 1번 칸 값에서 pan만 바꾼 값으로 시작한다. 실제 거치대에 맞춰 --pose 로 재서 고친다.
    slot_above: dict[int, Frame] = field(default_factory=lambda: {
        1: [-9.1, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN],
        2: [-24.0, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN],
        3: [-39.0, 25.2, -71.0, 95.3, 0.0, GRIP_OPEN],
    })
    slot_grasp: dict[int, Frame] = field(default_factory=lambda: {
        1: [-9.2, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN],
        2: [-24.0, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN],
        3: [-39.0, 46.4, -17.8, 86.7, -3.3, GRIP_OPEN],
    })

    # 건네기 패드: 위 공중 자세와 내려놓는 자세 (handover.json 19~22초 구간)
    handover_above: Frame = field(default_factory=lambda: [-38.6, 21.2, -46.1, 93.3, -5.1, GRIP_CLOSED])
    handover_place: Frame = field(default_factory=lambda: [-40.2, 45.4, -42.0, 95.2, -5.3, GRIP_CLOSED])

    # 이동 시간(초). 페르소나 motion_speed는 이 값을 나눠서 적용한다
    t_travel: float = 1.5     # 공중 자세 사이
    t_descend: float = 1.0    # 내려가기 / 올라오기
    t_grip: float = 0.6       # 집게 여닫기
    settle: float = 0.4       # 쥔 뒤 들어 올리기 전 대기


def with_grip(pose: Frame, grip: float) -> Frame:
    p = list(pose)
    p[GRIP_INDEX] = grip
    return p


class JointController:
    """자세표를 바탕으로 pick/place/handover/home을 수행한다. stop 이벤트가 켜지면 그 자리에서 멈춘다."""

    def __init__(self, follower: Follower, poses: Poses | None = None, fps: int = 30,
                 stop: threading.Event | None = None, speed: float = 1.0):
        self.f = follower
        self.p = poses or Poses()
        self.fps = fps
        self.stop = stop or threading.Event()
        self.speed = speed

    # ---- 기본 동작 -------------------------------------------------------
    def _go(self, pose: Frame, seconds: float) -> bool:
        return move_to(self.f, pose, max(0.2, seconds / max(self.speed, 0.1)), self.fps, self.stop)

    def _grip(self, value: float) -> bool:
        cur = observe(self.f)
        return self._go(with_grip(cur, value), self.p.t_grip)

    def current(self) -> Frame:
        return observe(self.f)

    # ---- 복합 동작 ------------------------------------------------------
    def home(self) -> bool:
        cur = observe(self.f)
        # 집게는 그대로 두고 팔만 대기 자세로 (쥔 물체를 떨어뜨리지 않게)
        return self._go(with_grip(self.p.home, cur[GRIP_INDEX]), self.p.t_travel)

    def pick(self, slot: int) -> bool:
        """칸 위로 → 집게 열기 → 내려가기 → 닫기 → 잠깐 대기 → 들어 올리기. 끝: 칸 위 공중, 쥔 상태."""
        above, grasp = self.p.slot_above[slot], self.p.slot_grasp[slot]
        steps = [
            lambda: self._go(with_grip(above, GRIP_OPEN), self.p.t_travel),
            lambda: self._go(with_grip(grasp, GRIP_OPEN), self.p.t_descend),
            lambda: self._grip(GRIP_CLOSED),
            lambda: self._wait(self.p.settle),
            lambda: self._go(with_grip(above, GRIP_CLOSED), self.p.t_descend),
        ]
        return all(s() for s in steps)

    def place(self, slot: int) -> bool:
        """쥔 채 칸 위로 → 내려가기 → 집게 열기 → 올라오기. 끝: 칸 위 공중, 연 상태."""
        above, grasp = self.p.slot_above[slot], self.p.slot_grasp[slot]
        steps = [
            lambda: self._go(with_grip(above, GRIP_CLOSED), self.p.t_travel),
            lambda: self._go(with_grip(grasp, GRIP_CLOSED), self.p.t_descend),
            lambda: self._grip(GRIP_OPEN),
            lambda: self._go(with_grip(above, GRIP_OPEN), self.p.t_descend),
        ]
        return all(s() for s in steps)

    def handover(self) -> bool:
        """쥔 채 건네기 패드 위로 → 내려놓기 → 집게 열기 → 올라오기."""
        steps = [
            lambda: self._go(with_grip(self.p.handover_above, GRIP_CLOSED), self.p.t_travel),
            lambda: self._go(with_grip(self.p.handover_place, GRIP_CLOSED), self.p.t_descend),
            lambda: self._grip(GRIP_OPEN),
            lambda: self._go(with_grip(self.p.handover_above, GRIP_OPEN), self.p.t_descend),
        ]
        return all(s() for s in steps)

    def _wait(self, seconds: float) -> bool:
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            if self.stop.is_set():
                return False
            time.sleep(0.02)
        return True
