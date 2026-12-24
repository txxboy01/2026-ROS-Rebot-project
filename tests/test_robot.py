"""로봇 제어 모듈 시험. 모터·LeRobot 없이 가짜 팔로워로 돈다."""
from __future__ import annotations

import threading
import time

import pytest

from app.robot import JOINTS, Motion, RobotConfig, So101Robot, play, record, required_motions
from app.robot.motions import _lerp
from app.robot.arm import Arm, ArmError
from app.robot.kinematics import SO101Kinematics
from app.robot.poses import GRIP_CLOSED, GRIP_OPEN, Poses, Slot, TaskController


class FakeFollower:
    """send_action으로 받은 목표를 바로 현재 자세로 삼는 가짜 팔로워."""

    def __init__(self, pos=None):
        self.pos = {f"{j}.pos": 0.0 for j in JOINTS} if pos is None else dict(pos)
        self.sent: list[dict] = []
        self.disconnected = False

    def get_observation(self):
        return dict(self.pos)

    def send_action(self, action):
        self.sent.append(dict(action))
        self.pos.update(action)
        return action

    def disconnect(self):
        self.disconnected = True


class FakeLeader:
    def __init__(self, frames):
        self.frames = list(frames)
        self.i = 0

    def get_action(self):
        f = self.frames[min(self.i, len(self.frames) - 1)]
        self.i += 1
        return {f"{j}.pos": v for j, v in zip(JOINTS, f)}


def motion(name, frames, fps=100):
    return Motion(name, fps, JOINTS, [list(f) for f in frames])


# ---- Motion -----------------------------------------------------------------

def test_motion_save_load_roundtrip(tmp_path):
    m = motion("home", [[0, 10, 20, 30, 40, 50], [1, 11, 21, 31, 41, 51]])
    path = m.save(tmp_path)
    assert path.name == "home.json"
    back = Motion.load(path)
    assert back.name == "home" and back.fps == 100 and back.frames == m.frames
    assert back.to_action(back.frames[0])["gripper.pos"] == 50.0


def test_record_follows_leader_and_stops(tmp_path):
    leader = FakeLeader([[i] * 6 for i in range(1000)])
    follower = FakeFollower()
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    m = record(leader, follower, "x", fps=200, stop=stop, max_s=10)
    assert 2 <= len(m.frames) < 200
    assert follower.sent[-1]["shoulder_pan.pos"] == m.frames[-1][0]


# ---- play ---------------------------------------------------------------------

def test_play_reaches_last_frame_and_interpolates():
    follower = FakeFollower()
    m = motion("m", [[0] * 6, [10] * 6, [20] * 6])
    assert play(follower, m, speed=1.0, approach_s=0.01, max_step_deg=100)
    assert follower.pos["elbow_flex.pos"] == 20.0
    # 접근 구간 + 프레임 2개 이상
    assert len(follower.sent) >= 3


def test_play_slow_speed_sends_more_frames():
    fast, slow = FakeFollower(), FakeFollower()
    m = motion("m", [[0] * 6, [30] * 6, [60] * 6, [90] * 6])
    play(fast, m, speed=1.0, approach_s=0.01, max_step_deg=100)
    play(slow, m, speed=0.25, approach_s=0.01, max_step_deg=100)
    assert len(slow.sent) > len(fast.sent) * 2
    assert slow.pos["gripper.pos"] == 90.0


def test_play_limits_step_per_tick():
    follower = FakeFollower()
    m = motion("jump", [[0] * 6, [50] * 6])      # 한 프레임에 50도 점프
    play(follower, m, speed=1.0, approach_s=0.01, max_step_deg=5)
    deltas = [abs(b["shoulder_lift.pos"] - a["shoulder_lift.pos"]) for a, b in zip(follower.sent, follower.sent[1:])]
    assert max(deltas) <= 5.0 + 1e-6
    assert follower.pos["shoulder_lift.pos"] == 50.0


def test_play_stops_on_event():
    follower = FakeFollower()
    m = motion("long", [[i] * 6 for i in range(200)], fps=100)
    stop = threading.Event()
    threading.Timer(0.05, stop.set).start()
    assert play(follower, m, speed=1.0, stop=stop, approach_s=0.0, max_step_deg=100) is False
    assert follower.pos["shoulder_pan.pos"] < 199


def test_lerp():
    assert _lerp([0, 10], [10, 20], 0.5) == [5, 15]


# ---- So101Robot (RobotBackend) -------------------------------------------------

@pytest.fixture
def robot(tmp_path):
    cfg = RobotConfig(motions_dir=tmp_path, approach_s=0.0, slots=3, mode="replay")
    for name in required_motions(3, "replay"):
        motion(name, [[0] * 6, [1] * 6], fps=1000).save(tmp_path)
    r = So101Robot(cfg, follower=FakeFollower())
    r.connect()
    return r


def test_capabilities_gripper_only(robot):
    assert robot.capabilities == {"gripper"}


def test_unknown_tool(robot):
    r = robot.run("fly", {})
    assert r["ok"] is False and "fly" in r["message"]


def test_go_home_and_gesture(robot):
    assert robot.run("go_home", {})["ok"]
    assert robot.run("gesture", {"name": "wave"})["ok"]
    assert robot.run("gesture", {"name": "dance"})["ok"] is False


def test_pick_from_slot_handover_and_place(robot):
    r = robot.run("pick_from_slot", {"slot": 2, "place": "사용자"})
    assert r["ok"] and "건넸" in r["message"]
    r = robot.run("pick_from_slot", {"slot": 1, "place": "3번 칸"})
    assert r["ok"] and "3번 칸" in r["message"]
    assert robot.run("pick_from_slot", {"slot": 1, "place": "1번 칸"})["ok"] is False
    assert robot.run("pick_from_slot", {"slot": 9, "place": "사용자"})["ok"] is False
    assert robot.run("pick_from_slot", {"slot": 1, "place": "저기"})["ok"] is False


def test_missing_motion_file_reports_name(tmp_path):
    r = So101Robot(RobotConfig(motions_dir=tmp_path, mode="replay"), follower=FakeFollower())
    r.connect()
    res = r.run("go_home", {})
    assert res["ok"] is False and "home" in res["message"]


def test_stop_from_other_thread_interrupts_run(tmp_path):
    cfg = RobotConfig(motions_dir=tmp_path, approach_s=0.0, mode="replay")
    motion("home", [[i] * 6 for i in range(300)], fps=100).save(tmp_path)
    follower = FakeFollower()
    r = So101Robot(cfg, follower=follower)
    r.connect()
    threading.Timer(0.05, r.stop).start()
    t0 = time.monotonic()
    res = r.run("go_home", {})
    assert res["ok"] is False and "정지" in res["message"]
    assert time.monotonic() - t0 < 2.0
    # 정지 후 현재 자세를 다시 보내 고정한다
    assert follower.sent[-1] == follower.get_observation()


def test_run_after_stop_works_again(robot):
    robot.stop()
    assert robot.run("go_home", {})["ok"]


def test_close_disconnects(robot):
    f = robot._follower
    robot.close()
    assert f.disconnected


# ---- 집게 보호 / joint 모드 ---------------------------------------------------

def test_play_clamps_gripper():
    follower = FakeFollower()
    m = motion("g", [[0, 0, 0, 0, 0, 30], [0, 0, 0, 0, 0, 0]])
    play(follower, m, approach_s=0.0, max_step_deg=100, grip_min=4.0)
    assert min(a["gripper.pos"] for a in follower.sent) >= 4.0


def fast_poses():
    return Poses(v_travel=1.0, v_descend=1.0, v_grip=1.0, settle=0.0)


def fast_arm(f, stop=None):
    """시험용: 세그먼트 최소 시간을 짧게."""
    import app.robot.arm as armmod
    a = Arm(f, stop, fps=200)
    a.max_speeds = {j: 1e6 for j in JOINTS}          # 즉시 도달
    a.planner.max_joint_speeds = a.max_speeds
    a.planner.min_duration = 0.01
    armmod.MIN_SEGMENT_S = 0.01
    return a


def test_joint_pick_sequence_ends_lifted_and_closed():
    f = FakeFollower()
    tc = TaskController(fast_arm(f), fast_poses())
    assert tc.pick(1)
    assert f.pos["gripper.pos"] == GRIP_CLOSED
    assert abs(f.pos["shoulder_lift.pos"] - tc.p.slots[1].above[1]) < 1e-6
    grips = [a["gripper.pos"] for a in f.sent if "gripper.pos" in a]
    assert GRIP_OPEN in grips and grips.index(GRIP_OPEN) < len(grips) - 1   # 열었다가 닫음


def test_joint_handover_opens_gripper():
    f = FakeFollower()
    tc = TaskController(fast_arm(f), fast_poses())
    assert tc.handover()
    assert f.pos["gripper.pos"] == GRIP_OPEN
    assert abs(f.pos["shoulder_pan.pos"] - tc.p.handover.above[0]) < 1e-6


def test_joint_mode_pick_from_slot_no_motion_files(tmp_path):
    r = So101Robot(RobotConfig(motions_dir=tmp_path, approach_s=0.0, mode="joint"),
                   follower=FakeFollower(), poses=fast_poses())
    r.connect()
    res = r.run("pick_from_slot", {"slot": 2, "place": "3번 칸"})
    assert res["ok"] and "3번 칸" in res["message"]
    assert r.run("go_home", {})["ok"]
    assert r.run("pick_from_slot", {"slot": 9, "place": "사용자"})["ok"] is False
    # 몸짓은 여전히 기록 파일이 필요
    res = r.run("gesture", {"name": "wave"})
    assert res["ok"] is False and "gesture_wave" in res["message"]


def test_joint_mode_stop_interrupts(tmp_path):
    f = FakeFollower()
    r = So101Robot(RobotConfig(motions_dir=tmp_path, approach_s=0.0, mode="joint"),
                   follower=f, poses=Poses(v_travel=0.05, v_descend=0.05))
    r.connect()
    threading.Timer(0.05, r.stop).start()
    t0 = time.monotonic()
    res = r.run("pick_from_slot", {"slot": 1, "place": "사용자"})
    assert res["ok"] is False and "정지" in res["message"]
    assert time.monotonic() - t0 < 1.5


def test_required_motions_by_mode():
    assert required_motions(3, "joint") == [f"gesture_{g}" for g in ("greet", "nod", "shake_head", "wave")]
    assert "pick_slot3" in required_motions(3, "replay")


# ---- 기구학 / 좌표 이동 ----------------------------------------------------------

COMFY = {"shoulder_pan": 0.0, "shoulder_lift": -30.0, "elbow_flex": 45.0, "wrist_flex": 20.0,
         "wrist_roll": 0.0, "gripper": 10.0}


def test_fk_reference_pose():
    k = SO101Kinematics()
    p = k.pose({j: 0.0 for j in JOINTS})
    assert abs(p["x"] - 391.36) < 0.05 and abs(p["z"] - 226.47) < 0.05 and abs(p["pitch"]) < 1e-6


def test_ik_round_trip_small():
    k = SO101Kinematics()
    tgt = k.pose(COMFY)
    seed = {**COMFY, "shoulder_lift": -20.0, "elbow_flex": 35.0}
    sol, info = k.ik(tgt, seed)
    assert info["converged"]
    p = k.pose(sol)
    assert abs(p["x"] - tgt["x"]) < 1 and abs(p["z"] - tgt["z"]) < 1


def test_arm_move_to_reaches_target_and_keeps_gripper():
    f = FakeFollower({f"{j}.pos": v for j, v in COMFY.items()})
    arm = fast_arm(f)
    p0 = arm.pose()
    assert arm.move_to(z=p0["z"] + 30, speed=1.0)
    p1 = arm.pose()
    assert abs(p1["z"] - (p0["z"] + 30)) < 1.5 and abs(p1["x"] - p0["x"]) < 1.5
    assert f.pos["gripper.pos"] == 10.0


def test_arm_move_to_rejects_unreachable():
    f = FakeFollower({f"{j}.pos": v for j, v in COMFY.items()})
    arm = fast_arm(f)
    with pytest.raises(ArmError):
        arm.move_to(x=900, speed=1.0)            # 최대 도달 거리 밖
    with pytest.raises(ArmError):
        arm.move_to(z=-50, speed=1.0)            # 책상 아래


def test_cartesian_slot_pick():
    f = FakeFollower({f"{j}.pos": v for j, v in COMFY.items()})
    arm = fast_arm(f)
    p0 = arm.pose()
    poses = fast_poses()
    poses.slots[1] = Slot(xyz=(p0["x"] - 30, p0["y"], 40.0), pitch=p0["pitch"], lift_mm=40)
    tc = TaskController(arm, poses)
    assert tc.pick(1)
    p = arm.pose()
    assert abs(p["z"] - 80.0) < 2 and f.pos["gripper.pos"] == GRIP_CLOSED


def test_backend_reports_unreachable_as_message(tmp_path):
    f = FakeFollower({f"{j}.pos": v for j, v in COMFY.items()})
    poses = fast_poses()
    poses.slots[1] = Slot(xyz=(900.0, 0.0, 40.0))
    r = So101Robot(RobotConfig(motions_dir=tmp_path, mode="joint"), follower=f, poses=poses)
    r.connect()
    res = r.run("pick_from_slot", {"slot": 1, "place": "사용자"})
    assert res["ok"] is False and "갈 수 없" in res["message"]


# ---- 통합: 팀원 CommandAgent(오프라인) → So101Robot ------------------------------

def test_agent_offline_drives_so101(tmp_path):
    from app.agent import AgentConfig, CommandAgent, EventLog, build_tools
    for g in ("greet", "nod", "shake_head", "wave"):
        motion(f"gesture_{g}", [[0] * 6, [1] * 6], fps=1000).save(tmp_path)
    r = So101Robot(RobotConfig(motions_dir=tmp_path, mode="joint"), follower=FakeFollower(), poses=fast_poses())
    r.connect()
    assert "pick_from_slot" in [t.name for t in build_tools(r.capabilities)]
    assert r.self_check() == {"ok": True, "joints": 6} and r.world() == []
    log = []
    agent = CommandAgent(r, AgentConfig(offline=True), on_event=EventLog(str(tmp_path / "ev.jsonl"), echo=log.append))
    agent.handle("1번 칸 거 줘")
    calls = [(e["name"], e["args"]) for e in log if e["type"] == "tool_call"]
    assert calls == [("pick_from_slot", {"slot": 1, "place": "사용자"})]
    # 카메라용 도구는 막다른 길이 되지 않는다
    assert r.run("hand_over", {"target_id": "slot_2"})["ok"]
    assert "pick_from_slot" in r.run("hand_over", {"target_id": "obj_7"})["message"]
    assert r.run("find_objects", {})["ok"] is False


def test_factory_mock_default(tmp_path):
    import argparse
    from app.robot.factory import add_robot_args, make_robot
    p = argparse.ArgumentParser(); add_robot_args(p)
    args = p.parse_args([])
    robot = make_robot(args, {"gripper", "vision.top"})
    assert type(robot).__name__ == "MockRobot" and "vision.top" in robot.capabilities
