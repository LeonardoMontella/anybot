"""The little protocol between anybot and its ROS 2 bridge, standard library only (both sides import this file,
from two different Python environments). One message = 8 bytes of lengths + a JSON header + raw bytes."""

from __future__ import annotations

import json
import socket
import struct

_HEAD = struct.Struct(">II")
MAX = 64 * 1024 * 1024


def send(sock: socket.socket, msg: dict, blob: bytes = b"") -> None:
    head = json.dumps(msg).encode()
    sock.sendall(_HEAD.pack(len(head), len(blob)) + head + blob)


def _exactly(sock: socket.socket, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        part = sock.recv(n - len(buf))
        if not part:
            raise ConnectionError("the other side closed the connection")
        buf += part
    return bytes(buf)


def recv(sock: socket.socket) -> tuple[dict, bytes]:
    nh, nb = _HEAD.unpack(_exactly(sock, _HEAD.size))
    if nh > MAX or nb > MAX:
        raise ConnectionError("bad message")
    return json.loads(_exactly(sock, nh)), _exactly(sock, nb)
