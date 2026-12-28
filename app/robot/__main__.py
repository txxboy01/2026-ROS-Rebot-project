"""로봇 제어 모듈 실행기.

    python -m app.robot --ports                      시리얼 포트 목록 (어느 게 로봇인지 표시)
    python -m app.robot --status                     동작 파일 준비 상태
    python -m app.robot --pose                       팔로워 토크를 끄고 손으로 움직이며 현재 관절값 보기 (자세표 작성용)
    python -m app.robot --teleop                     리더로 팔로워 움직여 보기 (기록 안 함)
    python -m app.robot --record gesture_wave        리더로 시연 → motions/gesture_wave.json 저장
    python -m app.robot --play gesture_wave --speed 0.7
    python -m app.robot --home                       대기 자세로
    python -m app.robot --pick 1                     1번 칸 집어 건네기 (자세표)
    python -m app.robot --goto 250 0 60              손끝을 (x y z) mm 로 직선 이동 (역기구학). --pitch 90 --roll 0
    python -m app.robot --fk-check                   팔을 수평으로 뻗은 뒤 실행: X≈390 Z≈226 이면 기구학 모델 OK
    python -m app.robot --tool pick_from_slot slot=2 place=사용자     도구 하나를 명령 모듈 없이 실행
    python -m app.robot --chat                       키보드 명령 → Claude → 실제 로봇 (app.agent 사용)

포트: --follower-port COM4 --leader-port COM3 또는 환경변수 ROBOT_FOLLOWER_PORT / ROBOT_LEADER_PORT.
로봇 포트가 하나만 보이면 자동으로 쓴다. 두 개 보이면 지정해야 한다.
동작 방식: --mode joint (기본, 자세표) / --mode replay (기록 재생). 환경변수 ROBOT_MODE.

동작이 끝나도 팔은 그 자리에 힘을 준 채 멈춘다(토크 유지). 힘을 빼려면 --release 를 붙인다.
기록 중에는 Enter로 시작, Enter로 끝낸다. 명령 뒤에 다른 글자를 붙여 넣지 않는다.
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading
import time

from .arm import ArmError
from .backend import So101Robot, required_motions
from .config import JOINTS, RobotConfig
from .motions import Motion, hold, list_motions, observe, play, record
from .ports import describe_ports, pick_ports


def _utf8() -> None:
    for s in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")


def _enter_thread(fn) -> None:
    """Enter를 기다렸다가 fn()을 부르는 백그라운드 스레드. 입력이 닫혀도 조용히 끝난다."""
    def run():
        try:
            input()
        except EOFError:
            return
        fn()
    threading.Thread(target=run, daemon=True).start()


def make_leader(cfg: RobotConfig):
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    if not cfg.leader_port:
        sys.exit("리더 포트를 모릅니다. --leader-port COM3")
    leader = SO101Leader(SO101LeaderConfig(port=cfg.leader_port, id=cfg.leader_id, use_degrees=True))
    leader.connect(calibrate=False)
    return leader


def _safe_disconnect(dev, name: str) -> None:
    try:
        dev.disconnect()
    except Exception as e:   # noqa: BLE001
        print(f"({name} 연결 해제 중 모터 오류, 무시: {str(e).splitlines()[0]})")


def _finish(robot: So101Robot, release: bool) -> None:
    """동작 후 정리. 기본은 토크 유지(팔이 안 떨어짐). --release 면 힘을 뺀다."""
    if release:
        robot.close()
    else:
        try:
            hold(robot._follower)
            robot._follower.bus.disconnect(disable_torque=False)   # 토크 유지한 채 포트만 닫기
        except Exception as e:   # noqa: BLE001
            print(f"(연결 해제 중 오류, 무시: {str(e).splitlines()[0]})")
        robot._follower = None
        print("(팔은 현재 자세를 유지합니다. 힘을 빼려면 --release)")


def _fmt(frame) -> str:
    return "  ".join(f"{j[:5]}={v:6.1f}" for j, v in zip(JOINTS, frame))


# ---- 명령 -----------------------------------------------------------------

def cmd_status(cfg: RobotConfig) -> int:
    have = set(list_motions(cfg.motions_dir))
    need = required_motions(cfg.slots, cfg.mode)
    print(f"동작 방식: {cfg.mode}   동작 파일 위치: {cfg.motions_dir}")
    for n in need:
        print(f"  {'✓' if n in have else '·'} {n}")
    extra = sorted(have - set(need))
    if extra:
        print("  그 밖에: " + ", ".join(extra))
    print(f"\n{len(have & set(need))}/{len(need)} 준비됨")
    if cfg.mode == "joint":
        print("joint 모드는 pick/place/handover/home 을 자세표(app/robot/poses.py)로 움직이므로 몸짓 파일만 필요합니다.")
    return 0


def cmd_pose(cfg: RobotConfig) -> int:
    """토크를 끄고 팔로워를 손으로 움직이며 관절값을 본다. 자세표를 채울 때 쓴다."""
    robot = So101Robot(cfg)
    robot.connect()
    f = robot._follower
    try:
        f.bus.disable_torque()
        print("토크를 껐습니다. 팔로워를 손으로 원하는 자세에 두세요. 1초마다 관절값과 손끝 좌표를 찍습니다. 끝내려면 Enter.")
        print("자세표(poses.py)에는 관절각 리스트를 그대로, 또는 xyz 를 Slot(xyz=(x, y, z)) 로 넣습니다.\n")
        stop = threading.Event()
        _enter_thread(stop.set)
        while not stop.is_set():
            fr = observe(f)
            try:
                ps = robot.arm.kin.pose(dict(zip(JOINTS, fr)))
                xyz = f"xyz=({ps['x']:6.1f}, {ps['y']:6.1f}, {ps['z']:6.1f}) pitch={ps['pitch']:5.1f}"
            except Exception:   # noqa: BLE001
                xyz = ""
            print(f"\r  [{', '.join(f'{v:6.1f}' for v in fr)}]   {xyz}   ", end="", flush=True)
            time.sleep(1.0)
        print()
    finally:
        try:
            f.bus.enable_torque()
        except Exception:   # noqa: BLE001
            pass
        _finish(robot, release=False)
    return 0


def cmd_record(cfg: RobotConfig, name: str | None, save: bool, release: bool) -> int:
    robot = So101Robot(cfg)
    robot.connect()
    leader = make_leader(cfg)
    stop = threading.Event()
    try:
        print("리더 암을 잡고 시작 자세에 두세요. Enter를 누르면 " + ("기록" if save else "원격조작") + " 시작, 다시 Enter로 끝.")
        input()
        _enter_thread(stop.set)

        def show(i, frame):
            if i % cfg.fps == 0:
                print(f"\r  {i / cfg.fps:5.1f}s  {_fmt(frame)}", end="", flush=True)

        motion = record(leader, robot._follower, name or "teleop", fps=cfg.fps, stop=stop, max_s=120, on_frame=show)
        print()
        if save and name:
            path = motion.save(cfg.motions_dir)
            print(f"저장: {path}  ({len(motion.frames)}프레임, {motion.duration_s:.1f}초)")
            print(f"바로 재생해 보려면: python -m app.robot --play {name} --follower-port {cfg.follower_port}")
    finally:
        _safe_disconnect(leader, "리더")
        _finish(robot, release)
    return 0


def cmd_play(cfg: RobotConfig, name: str, speed: float, release: bool) -> int:
    path = cfg.motions_dir / f"{name}.json"
    if not path.exists():
        print(f"동작 파일이 없습니다: {path}")
        print(f"먼저 기록하세요: python -m app.robot --record {name}")
        return 1
    robot = So101Robot(cfg)
    robot.connect()
    stop = threading.Event()
    try:
        motion = Motion.load(path)
        print(f"{name}: {len(motion.frames)}프레임 {motion.duration_s:.1f}초, 속도 {speed}x. 멈추려면 Enter.")
        _enter_thread(stop.set)
        ok = play(robot._follower, motion, speed=speed, stop=stop, approach_s=cfg.approach_s,
                  max_step_deg=cfg.max_step_deg)
        print("완료" if ok else "정지됨")
    finally:
        _finish(robot, release)
    return 0


def cmd_tool(cfg: RobotConfig, tool: str, kv: list[str], speed: float, release: bool) -> int:
    args: dict = {}
    for item in kv:
        k, _, v = item.partition("=")
        args[k] = int(v) if v.isdigit() else v
    robot = So101Robot(cfg)
    robot.connect()
    try:
        robot.speed = speed
        _enter_thread(robot.stop)
        print(f"→ {tool}({args})   [{cfg.mode}]   (멈추려면 Enter)")
        t0 = time.monotonic()
        res = robot.run(tool, args)
        print(f"← {res}   ({time.monotonic() - t0:.1f}초)")
    finally:
        _finish(robot, release)
    return 0


def cmd_goto(cfg: RobotConfig, xyz: list[float], pitch: float, roll: float, speed: float, release: bool) -> int:
    robot = So101Robot(cfg)
    robot.connect()
    try:
        before = robot.arm.pose()
        print(f"지금 손끝: x={before['x']:.1f} y={before['y']:.1f} z={before['z']:.1f} pitch={before['pitch']:.1f}")
        print(f"목표     : x={xyz[0]:.1f} y={xyz[1]:.1f} z={xyz[2]:.1f} pitch={pitch:.1f} roll={roll:.1f}  (멈추려면 Enter)")
        _enter_thread(robot.stop)
        try:
            ok = robot.arm.move_to(x=xyz[0], y=xyz[1], z=xyz[2], pitch=pitch, roll=roll, speed=min(1.0, speed * 0.3))
        except ArmError as e:
            print(f"갈 수 없습니다: {e}")
            return 1
        after = robot.arm.pose()
        print(("완료" if ok else "정지됨") + f"  → x={after['x']:.1f} y={after['y']:.1f} z={after['z']:.1f}")
    finally:
        _finish(robot, release)
    return 0


def cmd_fk_check(cfg: RobotConfig) -> int:
    robot = So101Robot(cfg)
    robot.connect()
    try:
        q = robot.arm.read()
        ps = robot.arm.pose()
        print("관절: " + _fmt([q[j] for j in JOINTS]))
        print(f"손끝: x={ps['x']:.1f} y={ps['y']:.1f} z={ps['z']:.1f} mm, pitch={ps['pitch']:.1f}°")
        print("팔을 앞으로 수평하게 뻗은 상태라면 기준은 x≈390, y≈0, z≈226, pitch≈0 입니다.")
        print("일정하게 어긋나면 app/robot/kinematics.json 의 joint_offsets_deg 로 보정하세요.")
    finally:
        _finish(robot, release=False)
    return 0


def cmd_chat(cfg: RobotConfig, speed: float) -> int:
    """명령 모듈을 실제 로봇에 연결해 키보드로 시험."""
    from app.agent import CommandAgent, EventLog
    from app.agent.__main__ import show_reply
    from app.tts import load_env_file

    load_env_file()
    robot = So101Robot(cfg)
    robot.connect()
    try:
        robot.speed = speed
        events = EventLog("logs/events.jsonl", echo=lambda e: print(f"   · {e['type']}: {e.get('name', e.get('message', ''))}")
                          if e["type"] in {"tool_call", "tool_result"} else None)
        agent = CommandAgent(robot, on_event=events)
        print("명령을 입력하세요. /stop 정지, /quit 끝.")
        while True:
            try:
                text = input("> ").strip()
            except (EOFError, KeyboardInterrupt):
                break
            if text == "/quit":
                break
            if text == "/stop":
                robot.stop()
                agent.cancel()
                continue
            if text:
                show_reply(agent.handle(text))
    finally:
        _finish(robot, release=False)
    return 0


def main(argv: list[str] | None = None) -> int:
    _utf8()
    p = argparse.ArgumentParser(prog="python -m app.robot", description="SO-101 로봇 제어 모듈")
    p.add_argument("--ports", action="store_true", help="시리얼 포트 목록")
    p.add_argument("--status", action="store_true", help="동작 파일 준비 상태")
    p.add_argument("--pose", action="store_true", help="토크 끄고 손으로 움직이며 관절값 보기 (자세표 작성용)")
    p.add_argument("--teleop", action="store_true", help="리더로 팔로워 움직이기 (기록 안 함)")
    p.add_argument("--record", metavar="NAME", help="동작 기록 후 motions/NAME.json 저장")
    p.add_argument("--play", metavar="NAME", help="기록된 동작 재생")
    p.add_argument("--home", action="store_true", help="대기 자세로")
    p.add_argument("--pick", type=int, metavar="SLOT", help="N번 칸 집어 건네기 (joint 모드)")
    p.add_argument("--goto", nargs=3, type=float, metavar=("X", "Y", "Z"), help="손끝을 (x y z) mm 로 직선 이동")
    p.add_argument("--pitch", type=float, default=90.0, help="--goto 의 집게 기울기 (90 = 수직 아래)")
    p.add_argument("--roll", type=float, default=0.0, help="--goto 의 손목 회전")
    p.add_argument("--fk-check", action="store_true", help="현재 손끝 좌표 출력 (기구학 모델 확인)")
    p.add_argument("--tool", nargs="+", metavar="TOOL k=v", help="도구 실행. 예: --tool pick_from_slot slot=1 place=사용자")
    p.add_argument("--chat", action="store_true", help="키보드 명령 → Claude → 로봇")
    p.add_argument("--follower-port")
    p.add_argument("--leader-port")
    p.add_argument("--mode", choices=["joint", "replay"], help="동작 방식 (기본 joint, 환경변수 ROBOT_MODE)")
    p.add_argument("--speed", type=float, default=1.0, help="속도 배율 (기본 1.0)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("--release", action="store_true", help="끝날 때 토크를 꺼서 팔에 힘을 뺀다")
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.ports:
        print(describe_ports())
        return 0

    cfg = RobotConfig(fps=args.fps, speed=args.speed)
    if args.mode:
        cfg.mode = args.mode
    if args.follower_port:
        cfg.follower_port = args.follower_port
    if args.leader_port:
        cfg.leader_port = args.leader_port

    if args.status:
        return cmd_status(cfg)

    needs_leader = args.teleop or args.record
    cfg.follower_port, cfg.leader_port = pick_ports(cfg.follower_port, cfg.leader_port)
    if not cfg.follower_port or (needs_leader and not cfg.leader_port):
        print(describe_ports())
        sys.exit("\n포트를 지정하세요: --follower-port COM4" + (" --leader-port COM3" if needs_leader else ""))
    print(f"팔로워 {cfg.follower_port}" + (f" / 리더 {cfg.leader_port}" if needs_leader else ""))

    if args.pose:
        return cmd_pose(cfg)
    if args.teleop:
        return cmd_record(cfg, None, save=False, release=args.release)
    if args.record:
        return cmd_record(cfg, args.record, save=True, release=args.release)
    if args.play:
        return cmd_play(cfg, args.play, args.speed, args.release)
    if args.home:
        return cmd_tool(cfg, "go_home", [], args.speed, args.release)
    if args.pick is not None:
        return cmd_tool(cfg, "pick_from_slot", [f"slot={args.pick}", "place=사용자"], args.speed, args.release)
    if args.goto:
        return cmd_goto(cfg, args.goto, args.pitch, args.roll, args.speed, args.release)
    if args.fk_check:
        return cmd_fk_check(cfg)
    if args.tool:
        return cmd_tool(cfg, args.tool[0], args.tool[1:], args.speed, args.release)
    if args.chat:
        return cmd_chat(cfg, args.speed)
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
