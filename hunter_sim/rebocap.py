"""Receive Rebocap's VMC bone poses over OSC/UDP."""

import socket
from dataclasses import dataclass, field
from math import hypot, isfinite
from struct import Struct
from struct import error as StructError

DEFAULT_PORT = 39539
FRAME_TIMEOUT = 0.4
SIDES = ("Left", "Right")
TORSO = ("Spine", "Chest", "UpperChest")
LIMBS = ("UpperLeg", "LowerLeg", "Foot", "UpperArm", "LowerArm", "Hand")
REQUIRED = {"Hips"} | {side + limb for side in SIDES for limb in LIMBS}
BONES = REQUIRED | set(TORSO) | {side + "Shoulder" for side in SIDES}
ROOT = "root"
Quaternion = tuple[float, float, float, float]
Position = tuple[float, float, float]
POSE = Struct(">7f")
SIZE = Struct(">i")


@dataclass(frozen=True)
class PoseFrame:
    rotations: dict[str, Quaternion]
    received_at: float
    positions: dict[str, Position] = field(default_factory=dict)


def osc_string(packet: bytes, offset: int) -> tuple[str, int]:
    end = packet.index(b"\0", offset)
    next_offset = (end + 4) & ~3
    if next_offset > len(packet) or any(packet[end:next_offset]):
        raise ValueError("Invalid OSC string padding")
    return packet[offset:end].decode("utf-8"), next_offset


def pose_messages(packet: bytes, depth: int = 0):
    if packet.startswith(b"#bundle\0"):
        if len(packet) < 16 or depth >= 4:
            raise ValueError("Invalid OSC bundle")
        offset = 16  # Bundle header and timetag.
        while offset < len(packet):
            size = SIZE.unpack_from(packet, offset)[0]
            start = offset + SIZE.size
            offset = start + size
            if size <= 0 or size % 4 or offset > len(packet):
                raise ValueError("Invalid OSC bundle element size")
            yield from pose_messages(packet[start:offset], depth + 1)
        return

    address, offset = osc_string(packet, 0)
    if address not in ("/VMC/Ext/Bone/Pos", "/VMC/Ext/Root/Pos"):
        return
    types, offset = osc_string(packet, offset)
    if types != ",sfffffff" and not (
        address.endswith("/Root/Pos") and types == ",sfffffffffffff"
    ):
        return
    name, offset = osc_string(packet, offset)
    if address.endswith("/Root/Pos"):
        name = ROOT
    elif name not in BONES:
        return
    pose = POSE.unpack_from(packet, offset)
    if len(packet) != offset + 4 * (len(types) - 2) or not all(map(isfinite, pose)):
        return
    px, py, pz, x, y, z, w = pose
    norm = hypot(w, x, y, z)
    if norm > 1e-6:
        yield name, ((w / norm, x / norm, y / norm, z / norm), (px, py, pz))


class RebocapReceiver:
    def __init__(self):
        self.socket: socket.socket | None = None
        self.latest: PoseFrame | None = None
        self.peer: tuple[str, int] | None = None
        self.last_packet = 0.0
        self.bones: dict[str, tuple[Quaternion, Position, float]] = {}
        self.updated: set[str] = set()

    @property
    def listening(self) -> bool:
        return self.socket is not None

    def listen(self, port: int, *, lan: bool = False) -> None:
        self.close()
        connection = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
                connection.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            connection.setblocking(False)
            connection.bind(("0.0.0.0" if lan else "127.0.0.1", port))
        except OSError:
            connection.close()
            raise
        self.socket = connection

    def close(self) -> None:
        if self.socket is not None:
            self.socket.close()
            self.socket = None
        self.latest = None
        self.peer = None
        self.bones.clear()
        self.updated.clear()

    def poll(self, now: float) -> PoseFrame | None:
        if self.socket is None:
            return None
        if self.peer is not None and now - self.last_packet > FRAME_TIMEOUT:
            self.latest = None
            self.peer = None
            self.bones.clear()
            self.updated.clear()

        # Drain bursts from senders that use one datagram per bone.
        for _ in range(512):
            try:
                packet, peer = self.socket.recvfrom(65535)
            except BlockingIOError:
                break
            if self.peer is not None and peer != self.peer:
                continue
            try:
                messages = dict(pose_messages(packet))
            except (ValueError, StructError):
                continue
            if messages:
                self.peer = peer
                self.last_packet = now
                self.bones.update(
                    {name: (*pose, now) for name, pose in messages.items()}
                )
                self.updated.update(messages)

        if REQUIRED <= self.updated and self.updated.intersection(TORSO):
            fresh = {
                name: (rotation, position)
                for name, (rotation, position, timestamp) in self.bones.items()
                if now - timestamp <= FRAME_TIMEOUT / 2
            }
            if REQUIRED <= fresh.keys() and set(TORSO).intersection(fresh):
                self.latest = PoseFrame(
                    {name: pose[0] for name, pose in fresh.items()},
                    now,
                    {name: pose[1] for name, pose in fresh.items()},
                )
                self.updated.clear()
        return self.frame(now)

    def frame(self, now: float) -> PoseFrame | None:
        if self.latest is not None and now - self.latest.received_at <= FRAME_TIMEOUT:
            return self.latest
        return None
