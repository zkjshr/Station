import json
import socket


class GodotRPCClient:
    def __init__(self, host="127.0.0.1", port=11008, timeout=60.0):
        self._sock = socket.create_connection((host, port), timeout=timeout)
        self._sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._sock.settimeout(timeout)
        self._file = self._sock.makefile("rwb")
        self._next_id = 0

    def call(self, method, params=None):
        self._next_id += 1
        request_id = self._next_id
        request = {"id": request_id, "method": method, "params": params or {}}
        self._file.write((json.dumps(request) + "\n").encode("utf-8"))
        self._file.flush()
        while True:
            line = self._file.readline()
            if not line:
                raise ConnectionError("Godot closed the WorldRPC connection")
            response = json.loads(line.decode("utf-8"))
            if response.get("id") != request_id:
                continue
            if response.get("error") is not None:
                raise RuntimeError(f"WorldRPC {method}: {response['error']}")
            return response["result"]

    def close(self):
        try:
            self._file.close()
        finally:
            self._sock.close()
