"""Realtime API WebSocket 연결. 이벤트는 JSON 딕셔너리로 주고받는다."""
from __future__ import annotations

import json
from typing import Protocol

from .config import ENV_API_KEY, RealtimeConfig


class RealtimeError(Exception):
    def __init__(self, message: str, fatal: bool = False):
        super().__init__(message)
        self.fatal = fatal   # True면 다시 연결해도 소용없음 (키 없음, 키 오류)


class Transport(Protocol):
    def send(self, event: dict) -> None: ...

    def recv(self) -> dict | None:
        """다음 서버 이벤트. 연결이 끊기면 None."""
        ...

    def close(self) -> None: ...


class WebSocketTransport:
    def __init__(self, ws):
        self._ws = ws

    @classmethod
    def open(cls, cfg: RealtimeConfig) -> "WebSocketTransport":
        from websockets.exceptions import InvalidStatus
        from websockets.sync.client import connect

        key = cfg.key()
        if not key:
            raise RealtimeError(f"{ENV_API_KEY}가 없습니다. 저장소 최상위 .env 파일에 넣어 주세요.", fatal=True)
        try:
            ws = connect(f"{cfg.url}?model={cfg.model}",
                         additional_headers={"Authorization": f"Bearer {key}"},
                         open_timeout=cfg.connect_timeout_s, max_size=None)
        except InvalidStatus as e:
            status = e.response.status_code
            body = e.response.body.decode("utf-8", "replace")[:300] if e.response.body else ""
            raise RealtimeError(f"연결 거부 {status}: {body}", fatal=status in (401, 403)) from e
        except (OSError, TimeoutError) as e:
            raise RealtimeError(f"연결 실패: {e}") from e
        return cls(ws)

    def send(self, event: dict) -> None:
        self._ws.send(json.dumps(event, ensure_ascii=False))

    def recv(self) -> dict | None:
        from websockets.exceptions import ConnectionClosed

        try:
            return json.loads(self._ws.recv())
        except ConnectionClosed:
            return None

    def close(self) -> None:
        self._ws.close()
