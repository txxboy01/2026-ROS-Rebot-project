"""COM 포트 찾기. Windows는 USB를 다시 꽂거나 허브를 거치면 번호가 바뀌므로 실행할 때마다 확인한다.

로보시지 SO-101 베이스의 USB-시리얼 칩은 CH343이라 장치 설명에 'CH343'이 들어간다.
"""
from __future__ import annotations

from dataclasses import dataclass

SERIAL_KEYWORDS = ("CH343", "CH340", "CH341", "CP210", "USB-SERIAL", "USB Serial")


@dataclass
class PortInfo:
    device: str          # 'COM3'
    description: str     # 'USB-Enhanced-SERIAL CH343 (COM3)'
    serial_number: str | None

    def __str__(self) -> str:
        return f"{self.device}  {self.description}" + (f"  S/N {self.serial_number}" if self.serial_number else "")


def list_ports() -> list[PortInfo]:
    """지금 보이는 시리얼 포트 전부."""
    from serial.tools import list_ports as _lp   # pyserial (lerobot[feetech]에 포함)

    return [PortInfo(p.device, p.description or "", p.serial_number) for p in _lp.comports()]


def robot_ports() -> list[PortInfo]:
    """로봇 컨트롤러로 보이는 포트만 (CH343 등 USB-시리얼 칩)."""
    return [p for p in list_ports() if any(k.lower() in p.description.lower() for k in SERIAL_KEYWORDS)]


def pick_ports(follower: str | None, leader: str | None) -> tuple[str | None, str | None]:
    """포트가 지정되지 않았을 때 자동으로 고른다.

    - 지정된 쪽은 그대로 쓴다
    - 로봇 포트가 하나뿐이면 지정 안 된 쪽에 그것을 준다 (한 암만 쓸 때)
    - 둘 다 비어 있고 포트가 둘이면 어느 게 팔로워인지 알 수 없으므로 None을 돌려준다 → 호출 쪽에서 묻는다
    """
    found = [p.device for p in robot_ports()]
    free = [d for d in found if d not in (follower, leader)]
    if follower is None and leader is None:
        if len(free) == 1:
            return free[0], None
        return None, None
    if follower is None and len(free) == 1:
        follower = free[0]
    elif leader is None and len(free) == 1:
        leader = free[0]
    return follower, leader


def describe_ports() -> str:
    ports = list_ports()
    if not ports:
        return "시리얼 포트가 없습니다. USB 케이블(데이터용)과 전원, 장치 관리자의 '포트(COM & LPT)'를 확인하세요."
    lines = [str(p) + ("   ← 로봇" if p in robot_ports() else "") for p in ports]
    return "\n".join(lines)
