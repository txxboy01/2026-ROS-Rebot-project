## 로봇 제어 모듈 (`app/robot`)

SO-101 팔로워 암을 움직인다. 명령 모듈(`app/agent`)이 고른 도구를 `RobotBackend.run()`으로 받아 실행한다.

```
명령 모듈 → So101Robot.run("pick_from_slot", {slot: 2, place: "사용자"})
         → pick(2) → handover() → home()        (관절 각도 자세표 조합)
         → {"ok": True, "message": "2번 칸의 물체를 사용자에게 건넸습니다"}
```

동작 방식은 두 가지이고 `--mode` 또는 `ROBOT_MODE`로 고른다.

| 방식 | 동작을 만드는 법 | 쓰임 |
|---|---|---|
| **joint** (기본) | 자세표(`poses.py`)를 조합. 칸은 **관절 각도** 또는 **손끝 좌표(mm)**로 적고, 좌표는 역기구학으로 푼다. 궤적은 5차 다항식(MoveJ) / 직선(MoveL) | pick / place / handover / home |
| replay | 리더 암으로 시연한 궤적을 json으로 기록해 재생 (`motions/`) | 몸짓(greet/nod/wave…), joint 모드의 대체 |

둘 다 공구 거치대와 건네기 패드 위치가 고정돼 있어야 한다. 카메라로 위치를 찾는 기능(`vision.top`)은 다음 단계이며, 그때는 `TaskController.pick_at(x, y, z)` 로 바로 이어진다.

기구학(`kinematics.py`)·궤적(`motion.py`)·안전 연결 절차(`arm.py`의 `connect_follower`)는 기업 담당자가 공유한 참고 구현 [stresszero/so101-robot-control](https://github.com/stresszero/so101-robot-control) (MIT)에서 가져와 우리 모듈 구조에 맞췄다. 좌표계는 베이스 기준 mm, X 앞 / Y 왼쪽 / Z 위, pitch 90 = 집게 수직 아래.

```
app/robot/
  backend.py      So101Robot — 도구 → 동작 (RobotBackend)
  poses.py        자세표 Poses/Slot, TaskController (pick/place/handover/home/pick_at)
  arm.py          Arm — MoveJ/MoveL/집게, connect_follower (튐 없는 연결)
  kinematics.py   FK/IK (참고 구현)     kinematics.json  보정값·안전 한계
  motion.py       5차 보간, 직선 경로 계획 (참고 구현)
  motions.py      리더 암 기록·재생 (몸짓용)     motions/*.json
  ports.py        COM 포트 찾기
```

### 자세표 만들기·고치기 (joint 모드)

```bash
python -m app.robot --fk-check --follower-port COM4   # 처음 한 번: 팔을 수평으로 뻗고 실행. x≈390 z≈226 이면 모델 OK
python -m app.robot --pose --follower-port COM4       # 토크가 꺼진다. 팔을 손으로 옮기면 관절값과 손끝 xyz 가 1초마다 찍힌다
```
원하는 자세(칸 위 공중, 내려가 쥐는 위치, 건네기 패드)에 두고, `app/robot/poses.py`의 `Poses.slots`에 넣는다.
- 관절각으로: `Slot(above=[...], grasp=[...])`
- 좌표로: `Slot(xyz=(x, y, z))` — 쥐는 위치만 적으면 공중 자세는 `lift_mm`(기본 60) 위로 자동. 거치대가 밀리면 숫자 하나만 고친다.

집게는 `GRIP_CLOSED`(기본 4)보다 더 닫지 않는다 — 0까지 밀면 공구를 쥔 채 서보가 과부하로 멈춘다.
좌표 이동을 따로 시험하려면 `python -m app.robot --goto 250 0 60 --pitch 90`. 닿지 않거나 책상(z<0) 아래면 움직이지 않고 이유를 말한다.

### 설치

LeRobot은 torch를 끌고 오므로 conda 환경을 따로 두는 것을 권장한다 (기업 가이드 기준).

```bash
conda create -n lerobot python=3.12 -y
conda activate lerobot
pip install "lerobot[core_scripts,feetech]==0.6.1"
pip install -r requirements.txt          # 음성·명령 모듈까지 같은 환경에서 돌릴 때
```

### 하드웨어 연결 (로보시지 키트)

- 베이스 아래쪽: **전원 잭**(12V 어댑터)과 **USB-C**. 위쪽 3핀·4핀 커넥터는 서보 통신선이므로 USB를 꽂지 않는다 (서보 선에는 12V가 흘러 USB 포트가 망가진다).
- USB-C 포트가 케이스 안쪽에 있어 플러그 머리가 두꺼운 케이블은 끝까지 안 들어간다. 꽂을 때 PC에서 연결음이 나는지 확인.
- 충전 전용 케이블은 인식되지 않는다. 장치 관리자 → 포트(COM & LPT)에 `USB-Enhanced-SERIAL CH343 (COMx)`가 보여야 한다. 드라이버는 Windows 11이 자동으로 잡는다.
- COM 번호는 꽂는 포트·허브에 따라 바뀐다. 실행 전 `python -m app.robot --ports`로 확인.

### 처음 한 번: 캘리브레이션

```bash
lerobot-find-port                                                            # 어느 COM이 어느 암인지
lerobot-calibrate --robot.type=so101_follower --robot.port=COM4 --robot.id=follower
lerobot-calibrate --teleop.type=so101_leader  --teleop.port=COM3 --teleop.id=leader
```

- `id`는 `follower` / `leader`로 고정 (`app/robot/config.py`). 결과는 `~/.cache/huggingface/lerobot/calibration/`에 저장되고, 시연 PC를 바꾸면 그 폴더를 복사한다.
- 리더 암은 관절이 걸림 없이 계속 돌아가므로 기록 단계에서 **POS 값 800~3200 사이에서만** 움직인다. 0이나 4095가 보이면 한 바퀴를 넘긴 것이라 다시 한다.
- 팔로워는 걸리는 지점까지만. 가운데 자세에서 **양쪽 방향으로** 모두 움직여야 한다.

### 바로 써 보기

```bash
python -m app.robot --ports                       # 포트 확인
python -m app.robot --teleop                      # 리더로 팔로워 움직여 보기 (캘리브레이션 확인용)
python -m app.robot --status                      # 어떤 동작이 기록됐고 뭐가 남았는지
python -m app.robot --pose                        # 자세표용 관절값 읽기 (토크 꺼짐)
python -m app.robot --home                        # 대기 자세로
python -m app.robot --pick 1                      # 1번 칸 집어서 건네기 (joint)
python -m app.robot --record gesture_wave         # 몸짓 기록: Enter 시작 → 시연 → Enter 끝 (명령 뒤에 다른 글자 붙이지 않기)
python -m app.robot --play gesture_wave --speed 0.7
python -m app.robot --tool pick_from_slot slot=1 place=사용자     # 도구 단위 시험
python -m app.robot --tool pick_from_slot slot=1 place=사용자 --mode replay   # 기록 재생 방식으로
python -m app.robot --chat                        # 키보드 명령 → Claude → 실제 로봇
```

포트가 하나만 보이면 자동으로 쓴다. 둘 다 꽂혀 있으면 `--follower-port COM4 --leader-port COM3` (또는 환경변수 `ROBOT_FOLLOWER_PORT`, `ROBOT_LEADER_PORT`).

기록할 동작 목록과 요령은 [`motions/README.md`](motions/README.md).

### 다른 모듈에서 쓰기

```python
from app.robot import So101Robot, RobotConfig

robot = So101Robot(RobotConfig(follower_port="COM4"))
robot.connect()
agent = CommandAgent(robot, cfg, on_event=events)      # MockRobot 자리에 그대로
...
robot.close()
```

- `capabilities = {"gripper"}`. 카메라 인식이 없으므로 명령 모듈은 `pick_from_slot` / `go_home` / `gesture`만 LLM에 보여준다 (`--no-camera` 프로필과 같음).
- `run()`은 동작이 끝날 때까지 블로킹한다. 한 번에 하나만 실행된다.
- `stop()`은 어느 스레드에서 불러도 즉시 돌아오고, 재생 루프가 다음 주기(약 33ms)에 멈춘 뒤 현재 자세를 유지한다. 그 `run()`은 `{"ok": False, "message": "정지 신호로 멈췄습니다"}`를 돌려준다.
- `robot.speed`로 재생 속도를 바꾼다 (페르소나별 motion_speed). 0.5 느림, 1.0 기본, 1.5 빠름.
- 동작 파일이 없으면 `ok=False`와 함께 어떤 파일이 없는지 알려준다. LLM이 그대로 사용자에게 말한다.

### 안전

- 연결할 때 토크를 켜기 전에 '목표 = 현재 위치'를 먼저 써서 팔이 튀지 않는다. 캘리브레이션 프롬프트도 뜨지 않는다.
- 좌표 이동(MoveL)은 출발 전에 경로 전체를 역기구학으로 검사해, 닿지 않거나 최저 높이(`kinematics.json`의 `z_min_mm`) 아래이거나 관절이 급회전하면 거부한다.
- 캘리브레이션 범위(여유 2도)를 역기구학의 관절 한계로 쓴다.
- 동작이 끝나도 팔은 토크를 유지한 채 그 자리에 멈춘다 (떨어지지 않음). `--release`로 힘을 뺀다.
- 집게 닫힘 한계 `GRIP_CLOSED`: 기록 재생에서도 이 값 아래로는 닫지 않는다 (과부하 방지).
- 재생 시작 전 현재 자세에서 첫 프레임까지 1.5초 동안 보간 이동 (급출발 방지).
- 한 주기에 어느 관절도 `max_step_deg`(기본 4도)보다 많이 움직이지 않도록 자동으로 느려진다.
- 음성 "멈춰"와 화면 정지 버튼은 `stop()`으로 들어온다. **물리 비상정지 스위치는 별도**이고, 소프트웨어 정지는 보조 수단이다.
- LeRobot이 연결 시 모터 최대 토크를 50%로 제한한다 (`so_follower.py` configure).

### 시험

```bash
pytest tests/test_robot.py -q     # 모터 없이: 기록·재생·정지·집게 한계·FK 기준값·IK·MoveL 거부·좌표 칸 집기·도구 매핑 (27개)
```

### 알아둘 점

- `app/agent/tools.py`의 `slot` enum(1~3)과 `RobotConfig.slots`가 같아야 한다. 칸을 늘리면 둘 다 바꾼다.
- 거치대·매트를 옮기면 동작을 전부 다시 기록해야 한다. 테이프로 위치를 표시해 둔다.
- 그리퍼 힘이 약하므로 실제 공구 대신 경량 모형(손잡이 각형, 15~25mm)과 집게 안쪽 미끄럼 방지 패드를 쓴다.
- 카메라 객체 인식(`vision.top`)은 범위 밖. 붙일 때는 `capabilities`에 추가하고 `_find_objects`, `_pick_and_place`, `_hand_over`, `_tidy_up`을 구현하면 명령 모듈 쪽은 바꿀 것이 없다.
