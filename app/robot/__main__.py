"""로봇 제어 모듈 실행기.

    python -m app.robot --ports                      시리얼 포트 목록 (어느 게 로봇인지 표시)
    python -m app.robot --status                     기록된 동작 / 아직 없는 동작
    python -m app.robot --teleop                     리더로 팔로워 움직여 보기 (기록 안 함)
    python -m app.robot --record pick_slot1          리더로 시연 → motions/pick_slot1.json 저장
    python -m app.robot --play pick_slot1 --speed 0.7
    python -m app.robot --home                       home 동작 재생
    python -m app.robot --tool pick_from_slot slot=2 place=사용자     도구 하나를 명령 모듈 없이 실행
    python -m app.robot --chat                       키보드 명령 → Claude → 실제 로봇 (app.agent 사용)

포트는 --follower-port COM4 --leader-port COM3 또는 환경변수 ROBOT_FOLLOWER_PORT / ROBOT_LEADER_PORT.
로봇 포트가 하나만 보이면 자동으로 쓴다. 두 개 보이면 지정해야 한다 (어느 게 팔로워인지 알 수 없으므로).

기록 중에는 터미널에서 Enter로 시작, Enter로 끝낸다. 정지는 Ctrl+C.
"""
from __future__ import annotations

import argparse
import logging
import sys
import threading

from .backend import So101Robot, required_motions
from .config import RobotConfig
from .motions import Motion, list_motions, play, record
from .ports import describe_ports, pick_ports


def _utf8() -> None:
    for s in (sys.stdin, sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(encoding="utf-8")


def make_leader(cfg: RobotConfig):
    from lerobot.teleoperators.so_leader import SO101Leader, SO101LeaderConfig

    if not cfg.leader_port:
        sys.exit("리더 포트를 모릅니다. --leader-port COM3")
    leader = SO101Leader(SO101LeaderConfig(port=cfg.leader_port, id=cfg.leader_id, use_degrees=True))
    leader.connect(calibrate=False)
    return leader


def cmd_status(cfg: RobotConfig) -> int:
    have = set(list_motions(cfg.motions_dir))
    need = required_motions(cfg.slots)
    print(f"동작 파일 위치: {cfg.motions_dir}")
    for n in need:
        print(f"  {'✓' if n in have else '·'} {n}")
    extra = sorted(have - set(need))
    if extra:
        print("  그 밖에: " + ", ".join(extra))
    print(f"\n{len(have & set(need))}/{len(need)} 준비됨")
    return 0


def cmd_record(cfg: RobotConfig, name: str | None, save: bool) -> int:
    robot = So101Robot(cfg)
    robot.connect()
    leader = make_leader(cfg)
    stop = threading.Event()
    try:
        print("리더 암을 잡고 시작 자세에 두세요. Enter를 누르면 " + ("기록" if save else "원격조작") + " 시작, 다시 Enter로 끝.")
        input()
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()

        def show(i, frame):
            if i % cfg.fps == 0:
                print(f"\r  {i / cfg.fps:5.1f}s  " + "  ".join(f"{v:6.1f}" for v in frame), end="", flush=True)

        motion = record(leader, robot._follower, name or "teleop", fps=cfg.fps, stop=stop, max_s=120, on_frame=show)
        print()
        if save and name:
            path = motion.save(cfg.motions_dir)
            print(f"저장: {path}  ({len(motion.frames)}프레임, {motion.duration_s:.1f}초)")
            print("바로 재생해 보려면: python -m app.robot --play " + name)
    finally:
        leader.disconnect()
        robot.close()
    return 0


def cmd_play(cfg: RobotConfig, name: str, speed: float) -> int:
    robot = So101Robot(cfg)
    robot.connect()
    stop = threading.Event()
    try:
        motion = Motion.load(cfg.motions_dir / f"{name}.json")
        print(f"{name}: {len(motion.frames)}프레임 {motion.duration_s:.1f}초, 속도 {speed}x. 멈추려면 Enter.")
        threading.Thread(target=lambda: (input(), stop.set()), daemon=True).start()
        ok = play(robot._follower, motion, speed=speed, stop=stop, approach_s=cfg.approach_s, max_step_deg=cfg.max_step_deg)
        print("완료" if ok else "정지됨")
    finally:
        robot.close()
    return 0


def cmd_tool(cfg: RobotConfig, tool: str, kv: list[str], speed: float) -> int:
    args: dict = {}
    for item in kv:
        k, _, v = item.partition("=")
        args[k] = int(v) if v.isdigit() else v
    with So101Robot(cfg) as robot:
        robot.speed = speed
        threading.Thread(target=lambda: (input(), robot.stop()), daemon=True).start()
        print(f"→ {tool}({args})   (멈추려면 Enter)")
        print("←", robot.run(tool, args))
    return 0


def cmd_chat(cfg: RobotConfig, speed: float) -> int:
    """명령 모듈을 실제 로봇에 연결해 키보드로 시험. 음성까지 쓰려면 app.agent 쪽에 --robot 옵션을 넣는다."""
    from app.agent import CommandAgent, EventLog
    from app.agent.__main__ import show_reply
    from app.tts import load_env_file

    load_env_file()
    with So101Robot(cfg) as robot:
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
    return 0


def main(argv: list[str] | None = None) -> int:
    _utf8()
    p = argparse.ArgumentParser(prog="python -m app.robot", description="SO-101 로봇 제어 모듈")
    p.add_argument("--ports", action="store_true", help="시리얼 포트 목록")
    p.add_argument("--status", action="store_true", help="동작 파일 준비 상태")
    p.add_argument("--teleop", action="store_true", help="리더로 팔로워 움직이기 (기록 안 함)")
    p.add_argument("--record", metavar="NAME", help="동작 기록 후 motions/NAME.json 저장")
    p.add_argument("--play", metavar="NAME", help="동작 재생")
    p.add_argument("--home", action="store_true", help="home 동작 재생")
    p.add_argument("--tool", nargs="+", metavar="TOOL k=v", help="도구 실행. 예: --tool pick_from_slot slot=1 place=사용자")
    p.add_argument("--chat", action="store_true", help="키보드 명령 → Claude → 로봇")
    p.add_argument("--follower-port")
    p.add_argument("--leader-port")
    p.add_argument("--speed", type=float, default=1.0, help="재생 속도 배율 (기본 1.0)")
    p.add_argument("--fps", type=int, default=30)
    p.add_argument("-v", "--verbose", action="store_true")
    args = p.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING, format="%(levelname)s %(message)s")

    if args.ports:
        print(describe_ports())
        return 0

    cfg = RobotConfig(fps=args.fps, speed=args.speed)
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

    if args.teleop:
        return cmd_record(cfg, None, save=False)
    if args.record:
        return cmd_record(cfg, args.record, save=True)
    if args.play:
        return cmd_play(cfg, args.play, args.speed)
    if args.home:
        return cmd_play(cfg, "home", args.speed)
    if args.tool:
        return cmd_tool(cfg, args.tool[0], args.tool[1:], args.speed)
    if args.chat:
        return cmd_chat(cfg, args.speed)
    p.print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
