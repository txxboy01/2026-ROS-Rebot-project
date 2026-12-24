"""SO-101 로봇 제어 모듈. 명령 모듈(app/agent)의 RobotBackend를 구현한다.

    robot = So101Robot(RobotConfig(follower_port="COM4"))
    robot.connect()
    robot.run("pick_from_slot", {"slot": 2, "place": "사용자"})   # → {"ok": True, "message": ...}
    robot.stop()                                                   # 다른 스레드에서, 즉시 돌아옴
    robot.close()

동작 방식 (config.mode):
    "joint"   자세표(poses.py)를 조합해 움직인다. 기본. 칸은 관절 각도 또는 손끝 좌표(mm, 역기구학)로 적는다.
              궤적은 5차 다항식(MoveJ) / 직선(MoveL). arm.py·kinematics.py·motion.py 참고.
    "replay"  리더 암으로 기록한 궤적(motions/*.json)을 재생한다. 몸짓(gesture)은 항상 이 방식.

도구 → 동작:
    go_home                      home
    gesture(name)                motions/gesture_<name>.json 재생   greet / nod / shake_head / wave
    pick_from_slot(slot, place)  pick(slot) → handover() 또는 place(N) → home()

카메라 능력(vision.top)은 아직 선언하지 않는다. 명령 모듈은 pick_from_slot / go_home / gesture 만 LLM에 보인다.
"""
from __future__ import annotations

import logging
import re
import threading
from pathlib import Path

from .config import RobotConfig
from .arm import Arm, ArmError, connect_follower
from .motions import Motion, hold, list_motions, play
from .poses import GRIP_CLOSED, Poses, TaskController

log = logging.getLogger(__name__)

GESTURES = ("greet", "nod", "shake_head", "wave")
_SLOT_RE = re.compile(r"(\d+)\s*번\s*칸")
STOPPED = "정지 신호로 멈췄습니다"


class So101Robot:
    capabilities: set[str] = {"gripper"}

    def __init__(self, cfg: RobotConfig | None = None, follower=None, poses: Poses | None = None):
        """follower: 시험용 가짜 팔로워. None이면 connect()에서 LeRobot으로 만든다."""
        self.cfg = cfg or RobotConfig()
        self._follower = follower
        self._stop = threading.Event()
        self._lock = threading.Lock()           # 동작은 한 번에 하나
        self._motions: dict[str, Motion] = {}
        self.speed = self.cfg.speed
        self.poses = poses or Poses()
        self.arm: Arm | None = None
        self._task: TaskController | None = None

    # ---- 연결 ------------------------------------------------------------
    def connect(self) -> None:
        real = self._follower is None
        if real:
            if not self.cfg.follower_port:
                raise ValueError("팔로워 포트를 모릅니다. RobotConfig(follower_port='COM4') 또는 ROBOT_FOLLOWER_PORT")
            self._follower = connect_follower(self.cfg.follower_port, self.cfg.follower_id)
        self.arm = Arm(self._follower, self._stop, self.cfg.fps)
        if real:
            try:
                self.arm.apply_calibration_limits(self._follower.bus)
            except Exception as e:   # noqa: BLE001
                log.warning("캘리브레이션 한계를 IK에 반영하지 못했습니다 (모델 기본값 사용): %s", e)
        self._task = TaskController(self.arm, self.poses, self.speed)
        self.reload_motions()
        log.info("로봇 연결: %s, 모드 %s, 동작 파일 %d개", self.cfg.follower_port, self.cfg.mode, len(self._motions))

    def close(self) -> None:
        """연결을 끊는다. LeRobot disconnect는 토크를 끄므로 팔이 내려앉는다 — 끝낼 때만 부른다.
        모터 오류(과부하 등)로 disconnect가 실패해도 프로그램은 죽지 않는다."""
        if self._follower is not None and hasattr(self._follower, "disconnect"):
            try:
                self._follower.disconnect()
            except Exception as e:   # noqa: BLE001
                log.warning("disconnect 중 모터 오류 (무시): %s", str(e).splitlines()[0])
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
            if self._task:
                self._task.speed = self.speed
            try:
                return handler(**args)
            except TypeError as e:
                return {"ok": False, "message": f"'{tool}' 인자가 맞지 않습니다: {e}"}
            except KeyError as e:
                return {"ok": False, "message": f"자세표에 없는 칸입니다: {e}"}
            except ArmError as e:
                hold(self._follower)
                return {"ok": False, "message": f"그 위치로는 갈 수 없습니다: {e}"}
            except Exception as e:   # noqa: BLE001  모터 통신 오류 등
                log.exception("%s 실행 중 오류", tool)
                return {"ok": False, "message": f"로봇 오류: {str(e).splitlines()[0]}"}

    def stop(self) -> None:
        """정지어·정지 버튼. 어느 스레드에서 불러도 즉시 돌아온다. 동작 루프가 다음 주기에 멈춘다."""
        self._stop.set()

    # ---- 화면·실행기용 (app/web Console 이 있으면 쓴다) -------------------------
    def self_check(self) -> dict:
        """비상정지 해제 후 점검: 모터 6개가 읽히는지."""
        try:
            q = self.arm.read()
            return {"ok": len(q) == 6, "joints": len(q)}
        except Exception as e:   # noqa: BLE001
            return {"ok": False, "joints": 0, "error": str(e).splitlines()[0]}

    def world(self) -> list[dict]:
        """작업대 물체 목록. 카메라 인식이 없으므로 비어 있다 (화면은 칸만 그린다)."""
        return []

    def describe(self) -> str:
        return (f"SO-101 실제 로봇 ({self.cfg.follower_port}, 모드 {self.cfg.mode}, 칸 {self.cfg.slots}개, "
                f"동작 파일 {len(self._motions)}개)")

    # ---- 동작 실행 ---------------------------------------------------------
    def _play(self, *names: str) -> tuple[bool, str]:
        """기록된 동작 파일을 차례로 재생. (성공 여부, 실패 메시지)"""
        missing = [n for n in names if n not in self._motions]
        if missing:
            return False, (f"동작 파일이 없습니다: {', '.join(missing)}  "
                           f"(python -m app.robot --record {missing[0]} 로 먼저 기록)")
        for name in names:
            ok = play(self._follower, self._motions[name], speed=self.speed, stop=self._stop,
                      approach_s=self.cfg.approach_s, max_step_deg=self.cfg.max_step_deg,
                      grip_min=GRIP_CLOSED)
            if not ok:
                hold(self._follower)
                return False, STOPPED
        return True, ""

    def _seq(self, *steps) -> tuple[bool, str]:
        """관절 각도 동작을 차례로. 각 step은 bool을 돌려주는 호출 가능 객체."""
        for s in steps:
            if not s():
                hold(self._follower)
                return False, STOPPED
        return True, ""

    @staticmethod
    def _parse_place(place: str) -> int | None:
        """'2번 칸' → 2, '사용자' → 0, 그 밖에는 None."""
        if any(k in place for k in ("사용자", "손", "건네", "나한테", "나에게", "저한테")):
            return 0
        m = _SLOT_RE.search(place.replace(" ", ""))
        return int(m.group(1)) if m else None

    # ---- 도구 ---------------------------------------------------------------
    def _go_home(self) -> dict:
        if self.cfg.mode == "joint":
            ok, why = self._seq(self._task.home)
        else:
            ok, why = self._play("home")
        return {"ok": ok, "message": "대기 자세로 돌아왔습니다" if ok else why}

    def _gesture(self, name: str) -> dict:
        if name not in GESTURES:
            return {"ok": False, "message": f"모르는 몸짓: {name}"}
        ok, why = self._play(f"gesture_{name}")
        return {"ok": ok, "message": f"{name} 몸짓을 했습니다" if ok else why}

    def _pick_from_slot(self, slot: int, place: str) -> dict:
        slot = int(slot)
        if not 1 <= slot <= self.cfg.slots:
            return {"ok": False, "message": f"칸 번호는 1~{self.cfg.slots}입니다"}
        dest = self._parse_place(place)
        if dest is None:
            return {"ok": False, "message": f"'{place}'는 모르는 위치입니다. '사용자' 또는 'N번 칸'"}
        if dest == slot:
            return {"ok": False, "message": f"{slot}번 칸의 물체를 같은 칸에 놓을 수는 없습니다"}
        if dest != 0 and not 1 <= dest <= self.cfg.slots:
            return {"ok": False, "message": f"칸 번호는 1~{self.cfg.slots}입니다"}

        if self.cfg.mode == "joint":
            j = self._task
            if dest == 0:
                ok, why = self._seq(lambda: j.pick(slot), j.handover, j.home)
            else:
                ok, why = self._seq(lambda: j.pick(slot), lambda: j.place(dest), j.home)
        else:
            # 기록·재생: handover.json 은 "집기+건네기"를 한 번에 담고 있어 pick 없이 바로 재생
            if dest == 0:
                ok, why = self._play("handover", "home") if slot == 1 else \
                    self._play(f"pick_slot{slot}", "handover", "home")
            else:
                ok, why = self._play(f"pick_slot{slot}", f"place_slot{dest}", "home")

        msg = (f"{slot}번 칸의 물체를 사용자에게 건넸습니다" if dest == 0
               else f"{slot}번 칸의 물체를 {dest}번 칸에 놓았습니다")
        return {"ok": ok, "message": msg if ok else why}


    # ---- 카메라용 도구 (vision.top 이 없을 때의 대체 동작) -----------------------
    # find_objects 가 없으면 LLM 이 물체 id 를 알 수 없다. id 가 칸 번호처럼 생겼으면("slot_2", "2번 칸", "2")
    # 그 칸으로 처리하고, 아니면 pick_from_slot 을 쓰라고 안내한다. 카메라가 붙으면 여기를 실제 구현으로 바꾼다.
    _NO_VISION = "카메라 인식이 없어 물체 id로는 집을 수 없습니다. 칸 번호로 pick_from_slot 을 쓰세요"

    def _slot_from_id(self, target_id: str) -> int | None:
        m = re.search(r"(\d+)", str(target_id))
        n = int(m.group(1)) if m else None
        return n if n is not None and 1 <= n <= self.cfg.slots else None

    def _pick_and_place(self, target_id: str, place: str) -> dict:
        slot = self._slot_from_id(target_id)
        if slot is None:
            return {"ok": False, "message": self._NO_VISION}
        return self._pick_from_slot(slot, place)

    def _hand_over(self, target_id: str, orientation: str = "any") -> dict:
        slot = self._slot_from_id(target_id)
        if slot is None:
            return {"ok": False, "message": self._NO_VISION}
        return self._pick_from_slot(slot, "사용자")

    def _find_objects(self, color: str | None = None, kind: str | None = None) -> dict:
        return {"ok": False, "count": 0, "objects": [], "message": self._NO_VISION}

    def _tidy_up(self, rule: str = "kind") -> dict:
        return {"ok": False, "message": self._NO_VISION}


def required_motions(slots: int, mode: str = "joint") -> list[str]:
    """기록·재생에 필요한 동작 파일 이름. joint 모드에서는 몸짓만 필요하다."""
    names = [f"gesture_{g}" for g in GESTURES]
    if mode == "replay":
        names = ["home", "handover"] + [f"pick_slot{i}" for i in range(1, slots + 1)] \
            + [f"place_slot{i}" for i in range(1, slots + 1)] + names
    return names
