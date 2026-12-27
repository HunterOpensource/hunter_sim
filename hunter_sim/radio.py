"""Decode the iBUS remote frames that hunter_deploy's ec_radio node publishes.

The wire format, dead zone, channel scaling and mode switch mapping are ported
from ``hunter_deploy/src/ec_radio/src/radio_node.cpp`` so the simulator reacts
to the transmitter exactly as the deployed robot does.  ``RadioCommand`` carries
the fields of ``ec_radio/msg/Radio`` that the node fills in.
"""

import os
import re
import select
import stat
import termios
from dataclasses import dataclass
from pathlib import Path

DEFAULT_BAUD = 115200
FRAME_SIZE = 32
FRAME_TIMEOUT = 0.5
CHANNEL_COUNT = 8

# CH4–CH7 are the mode switches.  The first switch above 1500 µs wins, so only
# one may be held at a time.  Releasing all of them selects mode 1.
MODE_LABELS = {
    1: "阻尼待命",
    2: "站姿",
    3: "行走",
    4: "Mimic",
    5: "跟随",
}
MODE_CHANNELS = {2: "CH4", 3: "CH5", 4: "CH6", 5: "CH7"}

BAUD_RATES = {
    9600: termios.B9600,
    19200: termios.B19200,
    38400: termios.B38400,
    57600: termios.B57600,
    115200: termios.B115200,
    230400: termios.B230400,
}


@dataclass(frozen=True)
class RadioCommand:
    """Normalized stick commands in [-1, 1], switch mode and raw channels."""

    vx: float
    vy: float
    wz: float
    mode: int
    channels: tuple[int, ...]


def parse_frame(frame: bytes | bytearray) -> RadioCommand | None:
    """Decode one 32-byte iBUS frame the way radio_node.cpp does.

    Channels are 12-bit values packed little-endian in bytes 2..17 and clamped
    to the 1000–2000 µs servo range.  Bytes 18..31 are unused here, matching the
    deployed node, which does not check the iBUS checksum.
    """
    if len(frame) < FRAME_SIZE or frame[0] != 0x20 or frame[1] != 0x40:
        return None
    channels = []
    for i in range(CHANNEL_COUNT):
        value = ((frame[3 + 2 * i] & 0x0F) << 8) | frame[2 + 2 * i]
        channels.append(min(max(value, 1000), 2000))

    def deadzone(value: int) -> int:
        # ±10% of the 1000–2000 range: 1450–1550 µs is treated as centered.
        return 1500 if 1450 <= value <= 1550 else value

    turn = deadzone(channels[0])
    forward = deadzone(channels[2])
    side = deadzone(channels[3])
    mode = 1
    for i in range(4, 8):
        if channels[i] > 1500:
            mode = i - 2
            break
    return RadioCommand(
        vx=(forward - 1500) / 500.0,
        vy=-(side - 1500) / 500.0,
        wz=-(turn - 1500) / 500.0,
        mode=mode,
        channels=tuple(channels),
    )


class IbusStream:
    """Accumulate serial bytes and resynchronise on the frame header."""

    def __init__(self):
        self.buffer = bytearray()

    def feed(self, data: bytes | bytearray) -> list[RadioCommand]:
        self.buffer.extend(data)
        commands = []
        consumed = 0
        while len(self.buffer) - consumed >= FRAME_SIZE:
            if self.buffer[consumed] != 0x20 or self.buffer[consumed + 1] != 0x40:
                consumed += 1
                continue
            command = parse_frame(self.buffer[consumed : consumed + FRAME_SIZE])
            consumed += FRAME_SIZE
            if command is not None:
                commands.append(command)
        del self.buffer[:consumed]
        return commands


def is_usb_port(port: str) -> bool:
    """Only accept actual ttyUSB device nodes, including for ACL changes."""
    if not re.fullmatch(r"/dev/ttyUSB[0-9]+", port):
        return False
    try:
        return stat.S_ISCHR(os.lstat(port).st_mode)
    except OSError:
        return False  # A receiver may disappear during discovery.


def serial_ports() -> list[str]:
    ports = (str(path) for path in Path("/dev").glob("ttyUSB*"))
    return sorted(
        filter(is_usb_port, ports), key=lambda p: int(p.removeprefix("/dev/ttyUSB"))
    )


def permission_args(port: str) -> list[str]:
    """Arguments for pkexec. The desktop agent handles authentication."""
    if not is_usb_port(port):
        raise ValueError("串口不可用，请刷新后重新选择")
    return [
        "--disable-internal-agent",
        "/usr/bin/setfacl",
        "-m",
        f"u:{os.getuid()}:rw",
        "--",
        port,
    ]


class RadioReceiver:
    """Read an iBUS receiver over a serial device without blocking the UI."""

    def __init__(self):
        self.fd: int | None = None
        self.stream = IbusStream()
        self.latest: RadioCommand | None = None
        self.last_frame = 0.0

    @property
    def listening(self) -> bool:
        return self.fd is not None

    def listen(self, port: str, baud: int = DEFAULT_BAUD) -> None:
        self.close()
        speed = BAUD_RATES.get(baud)
        if speed is None:
            raise ValueError(f"不支持的波特率 {baud}")
        fd = os.open(port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        try:
            attributes = termios.tcgetattr(fd)
            attributes[0] = 0  # c_iflag: no input processing
            attributes[1] = 0  # c_oflag: no output processing
            attributes[2] = speed | termios.CS8 | termios.CREAD | termios.CLOCAL
            attributes[3] = 0  # c_lflag: raw
            attributes[4] = speed
            attributes[5] = speed
            attributes[6][termios.VMIN] = 0
            attributes[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSANOW, attributes)
            termios.tcflush(fd, termios.TCIOFLUSH)
        except termios.error as error:
            os.close(fd)
            raise OSError(*error.args) from error
        except BaseException:
            os.close(fd)
            raise
        self.fd = fd

    def close(self) -> None:
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None
        self.stream = IbusStream()
        self.latest = None
        self.last_frame = 0.0

    def poll(self, now: float) -> RadioCommand | None:
        """Return the newest command, or None when frames stop arriving."""
        if self.fd is None:
            return None
        try:
            for _ in range(16):
                if not select.select([self.fd], [], [], 0)[0]:
                    break
                chunk = os.read(self.fd, 4096)
                if not chunk:
                    raise OSError("串口已断开")
                for command in self.stream.feed(chunk):
                    self.latest = command
                    self.last_frame = now
        except OSError:
            self.close()
            raise
        if self.latest is not None and now - self.last_frame <= FRAME_TIMEOUT:
            return self.latest
        return None
