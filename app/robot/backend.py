"""SO-101 로봇 제어 모듈. 명령 모듈(app/agent)의 RobotBackend를 구현한다.

    robot = So101Robot(RobotConfig(follower_port="COM4"))
    robot.connect()
    robot.run("pick_from_slot", {"slot": 2, "place": "사용자"})   # → {"ok": True, "message": ...}
    robot.stop()                                                   # 다른 스레드에서, 즉시 돌아옴
    robot.close()

도구 → 동작 파일 매핑 (app/robot/motions/*.json):
    go_home                 home
    gesture(name)           gesture_<name>          greet / nod / shake_head / wave
    pick_from_slot(slot, place)
        place == "사용자"    pick_slot<slot> → handover → home
        place == "N번 칸"    pick_slot<slot> → place_slot<N> → home

카메라 능력(vision.top)은 선언하지 않는다. 그러면 명령 모듈이 find_objects/pick_and_place/tidy_up 도구를
LLM에 보여주지 않고 pick_from_slot만 쓴다. 객체 인식을 붙이면 capabilities에 "vision.top"을 더하고
_find_objects 등을 구현한다.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from .config import RobotConfig
from .motions import Motion, hold, list_motions, play

log = logging.getLogger(__name__)

GESTURES = ("greet", "nod", "shake_head", "wave")
_SLOT_RE = re.compile(r"(\d+)\s*번\s*칸")


class So101Robot:
    capabilities: set[str] = {"gripper"}

    def __init__(self, cfg: RobotConfig | None = None, follower=None):
        """follower: 시험용으로 가짜 팔로워를 넣을 수 있다. None이면 connect()에서 LeRobot으로 만든다."""
        self.cfg = cfg or RobotConfig()
        self._follower = follower
        self._stop = threading.Event()
        self._lock = threading.Lock()           # 동작은 한 번에 하나
        self._motions: dict[str, Motion] = {}
        self.speed = self.cfg.speed

    # ---- 연결 ------------------------------------------------------------
    def connect(self) -> None:
        if self._follower is None:
            from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

            if not self.cfg.follower_port:
                raise ValueError("팔로워 포트를 모릅니다. RobotConfig(follower_port='COM4') 또는 ROBOT_FOLLOWER_PORT")
            self._follower = SO101Follower(SO101FollowerConfig(
                port=self.cfg.follower_port, id=self.cfg.follower_id, use_degrees=True))
            self._follower.connect(calibrate=False)
        self.reload_motions()
        log.info("로봇 연결: %s, 동작 %d개", self.cfg.follower_port, len(self._motions))

    def close(self) -> None:
        if self._follower is not None and hasattr(self._follower, "disconnect"):
            try:
                self._follower.disconnect()
            except Exception as e:   # noqa: BLE001
                log.warning("disconnect 실패: %s", e)
        self._follower = None

    def __enter__(self):
        self.connect()
        return self

    def __exit__(self, *exc):
        self.close()

    def reload_motions(self) -> None:
        d = Path(self.cfg.motions_dir)
        self._motions = {name: Motion.load(d / f"{name}.json") for name in list_motions(d)}

    def has_motion(self, name: str) -> bool:
        return name in self._motions

    # ---- RobotBackend ----------------------------------------------------
    def run(self, tool: str, args: dict) -> dict:
        handler = getattr(self, f"_{tool}", None)
        if handler is None:
            return {"ok": False, "message": f"로봇이 '{tool}' 도구를 지원하지 않습니다"}
        with self._lock:
            self._stop.clear()
            try:
                return handler(**args)
            except TypeError as e:
                return {"ok": False, "message": f"'{tool}' 인자가 맞지 않습니다: {e}"}
            except Exception as e:   # noqa: BLE001  모터 통신 오류 등
                log.exception("%s 실행 중 오류", tool)
                return {"ok": False, "message": f"로봇 오류: {e}"}

    def stop(self) -> None:
        """정지어·정지 버튼. 어느 스레드에서 불러도 즉시 돌아온다. 재생 루프가 다음 주기에 멈춘다."""
        self._stop.set()

    # ---- 동작 재생 ---------------------------------------------------------
    def _play(self, *names: str) -> tuple[bool, str]:
        """동작 파일을 차례로 재생. (성공 여부, 실패 메시지)"""
        missing = [n for n in names if n not in self._motions]
        if missing:
            return False, f"동작 파일이 없습니다: {', '.join(missing)} (python -m app.robot --record 로 먼저 기록)"
        for name in names:
            ok = play(self._follower, self._motions[name], speed=self.speed, stop=self._stop,
                      approach_s=self.cfg.approach_s, max_step_deg=self.cfg.max_step_deg)
            if not ok:
                hold(self._follower)
                return False, "정지 신호로 멈췄습니다"
        return True, ""

    @staticmethod
    def _parse_place(place: str) -> int | None:
        """'2번 칸' → 2, '사용자' → 0, 그 밖에는 None."""
        if "사용자" in place or "손" in place or "건네" in place:
            return 0
        m = _SLOT_RE.search(place.replace(" ", ""))
        return int(m.group(1)) if m else None

    # ---- 도구 ---------------------------------------------------------------
    def _go_home(self) -> dict:
        ok, why = self._play("home")
        return {"ok": ok, "message": "대기 자세로 돌아왔습니다" if ok else why}

    def _gesture(self, name: str) -> dict:
        if name not in GESTURES:
            return {"ok": False, "message": f"모르는 몸짓: {name}"}
        ok, why = self._play(f"gesture_{name}")
        return {"ok": ok, "message": f"{name} 몸짓을 했습니다" if ok else why}

    def _pick_from_slot(self, slot: int, place: str) -> dict:
        if not 1 <= int(slot) <= self.cfg.slots:
            return {"ok": False, "message": f"칸 번호는 1~{self.cfg.slots}입니다"}
        dest = self._parse_place(place)
        if dest is None:
            return {"ok": False, "message": f"'{place}'는 모르는 위치입니다. '사용자' 또는 'N번 칸'"}
        if dest == slot:
            return {"ok": False, "message": f"{slot}번 칸의 물체를 같은 칸에 놓을 수는 없습니다"}
        if dest == 0:
            ok, why = self._play(f"pick_slot{slot}", "handover", "home")
            msg = f"{slot}번 칸의 물체를 사용자에게 건넸습니다"
        else:
            if not 1 <= dest <= self.cfg.slots:
                return {"ok": False, "message": f"칸 번호는 1~{self.cfg.slots}입니다"}
            ok, why = self._play(f"pick_slot{slot}", f"place_slot{dest}", "home")
            msg = f"{slot}번 칸의 물체를 {dest}번 칸에 놓았습니다"
        return {"ok": ok, "message": msg if ok else why}


def required_motions(slots: int) -> list[str]:
    """시연에 필요한 동작 파일 이름 전부. 기록 진행 상황 확인용."""
    names = ["home", "handover"]
    names += [f"pick_slot{i}" for i in range(1, slots + 1)]
    names += [f"place_slot{i}" for i in range(1, slots + 1)]
    names += [f"gesture_{g}" for g in GESTURES]
    return names
