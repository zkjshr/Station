"""Synchronous NDJSON client for the Godot WorldRPC server (one outstanding
request at a time; the server answers each before the next is sent)."""
from __future__ import annotations

import json
import socket


class GodotRPCClient:
    def __init__(self, host: str = "127.0.0.1", port: int = 11008, timeout: float = 60.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        # 关 Nagle:与 Godot 侧 set_no_delay 配对,消除 Windows 环回下
        # 小请求/大响应时 Nagle×延迟 ACK 的每步数百毫秒互锁等待
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(timeout)
        self._f = self._sock.makefile("rwb")
        self._next_id = 0

    def call(self, method: str, params: dict | None = None) -> dict:
        self._next_id += 1
        rid = self._next_id
        self._f.write((json.dumps({"id": rid, "method": method, "params": params or {}}) + "\n").encode())
        self._f.flush()
        while True:
            line = self._f.readline()
            if not line:
                raise ConnectionError("godot closed the RPC connection")
            resp = json.loads(line.decode())
            if resp.get("id") != rid:
                continue
            if resp.get("error") is not None:
                raise RuntimeError(f"RPC error for '{method}': {resp['error']}")
            return resp["result"]

    def close(self) -> None:
        try:
            self._f.close()
            self._sock.close()
        except OSError:
            pass
