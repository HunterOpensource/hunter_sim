"""Receive EC Glove Tool stream v1 over TCP or UDP on the simulation host."""

import json
import socket
from struct import Struct

HEADER = Struct("<2sIH")
MAGIC = b"\xec\x01"
DEFAULT_PORT = 8080


def _crc_entry(value: int) -> int:
    for _ in range(8):
        value = ((value << 1) ^ (7 if value & 0x80 else 0)) & 255
    return value


CRC_TABLE = bytes(_crc_entry(value) for value in range(256))


def _json_body(frame: bytes | bytearray) -> bytes | bytearray | None:
    # The reference servers frame any nonempty JSON text, independent of its schema.
    if len(frame) < 12:
        return None
    magic, _, size = HEADER.unpack_from(frame)
    if (
        magic != MAGIC
        or len(frame) != size + 10
        or frame[-1] != 0xCE
        or frame[8] != 0x11
    ):
        return None
    crc = 0
    for byte in memoryview(frame)[8:-2]:
        crc = CRC_TABLE[crc ^ byte]
    if crc != frame[-2]:
        return None
    return frame[9:-2]


def _decode_document(body: bytes | bytearray) -> dict | None:
    try:
        doc = json.loads(body.decode("utf-8"))
    except (ValueError, RecursionError):
        return None
    if (
        not isinstance(doc, dict)
        or doc.get("version") != 1
        or type(doc.get("sequence")) is not int
        or not 0 <= doc["sequence"] <= 0xFFFFFFFF
    ):
        return None
    return doc


def decode_frame(frame: bytes | bytearray) -> dict | None:
    body = _json_body(frame)
    return _decode_document(body) if body is not None else None


class GloveReceiver:
    def __init__(self):
        self.server: socket.socket | None = None
        self.client: socket.socket | None = None
        self.buffer = bytearray()
        self.tcp = True
        self.last_packet: float | None = None
        self.peer = None
        self.sequence = 0

    def listen(self, protocol: str, port: int, lan: bool) -> None:
        self.close()
        self.tcp = protocol == "TCP"
        server = socket.socket(
            socket.AF_INET, socket.SOCK_STREAM if self.tcp else socket.SOCK_DGRAM
        )
        try:
            if self.tcp:
                server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            server.setblocking(False)
            server.bind(("0.0.0.0" if lan else "127.0.0.1", port))
            if self.tcp:
                server.listen(1)
        except OSError:
            server.close()
            raise
        self.server = server

    def disconnect(self) -> None:
        if self.client is not None:
            self.client.close()
            self.client = None
        self.buffer.clear()
        self.last_packet = None
        self.peer = None

    def close(self) -> None:
        self.disconnect()
        if self.server is not None:
            self.server.close()
            self.server = None

    def _tcp_frames(self):
        if self.client is None:
            self.client, self.peer = self.server.accept()
            self.client.setblocking(False)
        for _ in range(8):
            try:
                chunk = self.client.recv(65536)
            except (ConnectionResetError, ConnectionAbortedError):
                chunk = b""
            if not chunk:
                self.disconnect()
                return
            self.buffer.extend(chunk)
            while len(self.buffer) >= HEADER.size:
                if not self.buffer.startswith(MAGIC):
                    start = self.buffer.find(MAGIC, 1)
                    if start < 0:
                        self.buffer[:] = (
                            self.buffer[-1:] if self.buffer.endswith(MAGIC[:1]) else b""
                        )
                        break
                    del self.buffer[:start]
                    continue
                _, _, size = HEADER.unpack_from(self.buffer)
                if size < 2:
                    del self.buffer[0]
                    continue
                end = size + 10
                if len(self.buffer) < end:
                    break
                body = _json_body(self.buffer[:end])
                if body is None:
                    del self.buffer[0]
                    continue
                del self.buffer[:end]
                doc = _decode_document(body)
                if doc is not None:
                    yield doc

    def poll(self, now: float) -> dict | None:
        if self.server is None:
            return None
        latest = None
        try:
            if self.tcp:
                for doc in self._tcp_frames():
                    latest = doc
                    self.last_packet = now
            else:
                for _ in range(64):
                    packet, peer = self.server.recvfrom(65535)
                    doc = decode_frame(packet)
                    if doc is None:
                        continue
                    if self.last_packet is not None and now - self.last_packet < 1.5:
                        delta = (doc["sequence"] - self.sequence) & 0xFFFFFFFF
                        if peer != self.peer or not 0 < delta < 0x80000000:
                            continue
                    self.peer, self.sequence = peer, doc["sequence"]
                    self.last_packet, latest = now, doc
        except BlockingIOError:
            pass
        return latest
