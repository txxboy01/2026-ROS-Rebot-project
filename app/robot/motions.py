"""동작 기록·재생.

리더 암으로 한 번 시연한 관절 궤적을 json으로 저장하고, 팔로워 암에서 그대로 재생한다.
모델 학습 없이 "집어 옮기기 / 정리 / 건네기"를 만드는 가장 단순한 방법이다. 공구와 거치대 위치를
고정해 두면 매번 같은 궤적으로 충분하다.

    motion = record(leader, follower, "pick_slot1", fps=30)   # 리더를 움직이면 팔로워가 따라오며 기록
    motion.save(MOTIONS_DIR)
    play(follower, Motion.load(MOTIONS_DIR / "pick_slot1.json"), stop=stop_event)

파일 형식 (motions/pick_slot1.json):
    {"name": "pick_slot1", "fps": 30, "joints": [...], "frames": [[deg, deg, ...], ...]}
    값은 LeRobot 캘리브레이션 기준의 각도(도). gripper만 0~100.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

from .config import JOINTS

Frame = list[float]


class Follower(Protocol):
    """LeRobot SO101Follower 중 여기서 쓰는 부분. 시험에서는 가짜를 넣는다."""

    def get_observation(self) -> dict: ...
    def send_action(self, action: dict) -> dict: ...


class Leader(Protocol):
    def get_action(self) -> dict: ...


@dataclass
class Motion:
    name: str
    fps: int
    joints: tuple[str, ...] = JOINTS
    frames: list[Frame] = field(default_factory=list)

    @property
    def duration_s(self) -> float:
        return len(self.frames) / self.fps if self.fps else 0.0

    def to_action(self, frame: Frame) -> dict[str, float]:
        return {f"{j}.pos": float(v) for j, v in zip(self.joints, frame)}

    def save(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        path = directory / f"{self.name}.json"
        path.write_text(json.dumps({
            "name": self.name, "fps": self.fps, "joints": list(self.joints),
            "frames": [[round(v, 2) for v in f] for f in self.frames],
        }, ensure_ascii=False), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "Motion":
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(d["name"], int(d["fps"]), tuple(d["joints"]), [list(map(float, f)) for f in d["frames"]])

    def simplified(self, min_change_deg: float = 0.5) -> "Motion":
        """거의 움직이지 않은 프레임을 줄여 파일을 작게 한다. 재생 길이는 유지한다 (프레임 수 유지)."""
        return self   # 필요해지면 구현. 지금은 fps 30 × 10초 = 300프레임이라 그대로 둔다


def observe(follower: Follower, joints: tuple[str, ...] = JOINTS) -> Frame:
    obs = follower.get_observation()
    return [float(obs[f"{j}.pos"]) for j in joints]


def record(leader: Leader, follower: Follower | None, name: str, fps: int = 30,
           stop: threading.Event | None = None, max_s: float = 30.0,
           on_frame=None) -> Motion:
    """리더 암을 읽어 궤적을 기록한다. follower를 주면 동시에 따라 움직인다(원격조작).

    stop 이벤트가 켜지거나 max_s가 지나면 끝난다. on_frame(i, frame)은 화면 표시용.
    """
    motion = Motion(name, fps)
    period = 1.0 / fps
    t_next = time.perf_counter()
    while not (stop and stop.is_set()) and len(motion.frames) < max_s * fps:
        action = leader.get_action()
        frame = [float(action[f"{j}.pos"]) for j in motion.joints]
        motion.frames.append(frame)
        if follower is not None:
            follower.send_action(motion.to_action(frame))
        if on_frame:
            on_frame(len(motion.frames), frame)
        t_next += period
        delay = t_next - time.perf_counter()
        if delay > 0:
            time.sleep(delay)
        else:
            t_next = time.perf_counter()
    return motion


def _lerp(a: Frame, b: Frame, t: float) -> Frame:
    return [x + (y - x) * t for x, y in zip(a, b)]


def move_to(follower: Follower, target: Frame, seconds: float, fps: int,
            stop: threading.Event | None = None, joints: tuple[str, ...] = JOINTS) -> bool:
    """현재 자세에서 target까지 seconds 동안 직선 보간으로 이동. 정지되면 False."""
    start = observe(follower, joints)
    n = max(1, int(seconds * fps))
    period = 1.0 / fps
    for i in range(1, n + 1):
        if stop and stop.is_set():
            return False
        frame = _lerp(start, target, i / n)
        follower.send_action({f"{j}.pos": v for j, v in zip(joints, frame)})
        time.sleep(period)
    return True


def play(follower: Follower, motion: Motion, speed: float = 1.0,
         stop: threading.Event | None = None, approach_s: float = 1.5,
         max_step_deg: float = 4.0, grip_min: float | None = None) -> bool:
    """기록된 궤적을 재생한다. 정지 이벤트가 켜지면 그 자리에서 멈추고 False를 돌려준다.

    - 먼저 현재 자세에서 첫 프레임까지 approach_s 동안 천천히 이동 (급출발 방지)
    - speed < 1이면 느리게, > 1이면 빠르게. 프레임 사이를 보간해서 어느 속도든 부드럽다
    - max_step_deg: 한 주기에 어느 관절도 이보다 많이 움직이지 않도록 속도를 자동으로 낮춘다
    - grip_min: 집게를 이 값보다 더 닫지 않는다 (공구를 쥔 채 끝까지 밀면 서보 과부하)
    """
    if not motion.frames:
        return True
    gi = motion.joints.index("gripper") if "gripper" in motion.joints else None

    def clamp(f: Frame) -> Frame:
        if grip_min is None or gi is None or f[gi] >= grip_min:
            return f
        f = list(f)
        f[gi] = grip_min
        return f

    if not move_to(follower, clamp(motion.frames[0]), approach_s, motion.fps, stop, motion.joints):
        return False
    period = 1.0 / motion.fps
    n = len(motion.frames)

    def sample(p: float) -> Frame:
        i = int(p)
        return clamp(_lerp(motion.frames[i], motion.frames[min(i + 1, n - 1)], p - i))

    pos = 0.0                      # 궤적 위의 위치 (프레임 단위, 실수)
    last = motion.frames[0]
    while pos < n - 1:
        if stop and stop.is_set():
            return False
        nxt = min(pos + speed, n - 1)
        frame = sample(nxt)
        # 안전: 한 주기 이동량이 max_step_deg를 넘으면 그만큼만 가고 궤적 진행도 늦춘다
        biggest = max(abs(a - b) for a, b in zip(frame, last))
        if biggest > max_step_deg:
            ratio = max_step_deg / biggest
            frame = _lerp(last, frame, ratio)
            nxt = pos + (nxt - pos) * ratio
        follower.send_action(motion.to_action(frame))
        last, pos = frame, nxt
        time.sleep(period)
    follower.send_action(motion.to_action(clamp(motion.frames[-1])))
    return True


def hold(follower: Follower) -> None:
    """현재 자세를 목표로 다시 보내 그 자리에 고정한다 (정지 직후, 팔이 처지지 않게)."""
    follower.send_action({f"{j}.pos": v for j, v in zip(JOINTS, observe(follower))})


def list_motions(directory: Path) -> list[str]:
    return sorted(p.stem for p in directory.glob("*.json"))
