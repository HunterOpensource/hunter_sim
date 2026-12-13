"""iBUS remote frames must decode exactly like hunter_deploy's radio_node."""

import os
import pty
import stat
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from hunter_sim.radio import (
    FRAME_SIZE,
    IbusStream,
    RadioReceiver,
    parse_frame,
    permission_args,
    serial_ports,
)


def frame(*channels, header=b"\x20\x40") -> bytes:
    """Build a 32-byte iBUS frame from channel values in microseconds."""
    values = list(channels) or [1500] * 8
    values += [1500] * (8 - len(values))
    body = bytearray(FRAME_SIZE)
    body[0:2] = header
    for i, value in enumerate(values):
        body[2 + 2 * i] = value & 0xFF
        body[3 + 2 * i] = (value >> 8) & 0x0F
    return bytes(body)


def close_fd(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


class RadioTests(unittest.TestCase):
    def test_discovery_only_lists_numbered_usb_devices_in_numeric_order(self):
        paths = [
            Path("/dev") / name
            for name in (
                "ttyUSB10",
                "ttyUSB1",
                "ttyUSB2",
                "ttyUSB3",
                "ttyUSB4",
                "ttyUSB5",
                "ttyUSB",
                "ttyUSB2.old",
                "ttyACM0",
            )
        ]

        def device(path):
            if path == "/dev/ttyUSB5":
                raise FileNotFoundError
            modes = {"/dev/ttyUSB3": stat.S_IFLNK, "/dev/ttyUSB4": stat.S_IFREG}
            return Mock(st_mode=modes.get(path, stat.S_IFCHR))

        with (
            patch.object(Path, "glob", return_value=paths),
            patch("hunter_sim.radio.os.lstat", side_effect=device),
        ):
            self.assertEqual(
                serial_ports(), ["/dev/ttyUSB1", "/dev/ttyUSB2", "/dev/ttyUSB10"]
            )
            for path in paths[3:]:
                with self.assertRaises(ValueError):
                    permission_args(str(path))
            self.assertEqual(
                permission_args("/dev/ttyUSB2"),
                [
                    "--disable-internal-agent",
                    "/usr/bin/setfacl",
                    "-m",
                    f"u:{os.getuid()}:rw",
                    "--",
                    "/dev/ttyUSB2",
                ],
            )

    def test_stick_scaling_and_deadzone(self):
        # vx = (ch2 - 1500) / 500, vy = -(ch3 - 1500) / 500, wz = -(ch0 - 1500) / 500.
        command = parse_frame(frame(1500, 1500, 2000, 1000))
        self.assertAlmostEqual(command.vx, 1.0)
        self.assertAlmostEqual(command.vy, 1.0)
        self.assertAlmostEqual(command.wz, 0.0)
        command = parse_frame(frame(2000, 1500, 1000, 2000))
        self.assertAlmostEqual(command.vx, -1.0)
        self.assertAlmostEqual(command.vy, -1.0)
        self.assertAlmostEqual(command.wz, -1.0)
        # The ±10% dead zone covers 1450–1550 µs on the three stick axes only.
        for value in (1450, 1500, 1550):
            command = parse_frame(frame(value, value, value, value))
            self.assertEqual((command.vx, command.vy, command.wz), (0.0, 0.0, 0.0))
        command = parse_frame(frame(1551, 1551, 1551, 1551))
        self.assertAlmostEqual(command.wz, -0.102)
        self.assertAlmostEqual(command.vx, 0.102)
        self.assertAlmostEqual(command.vy, -0.102)
        command = parse_frame(frame(1449, 1449, 1449, 1449))
        self.assertAlmostEqual(command.wz, 0.102)
        self.assertAlmostEqual(command.vx, -0.102)
        self.assertAlmostEqual(command.vy, 0.102)

    def test_channel_clamp_and_raw_readout(self):
        command = parse_frame(frame(0, 4095, 300, 3000, 0, 0, 0, 0))
        self.assertEqual(
            command.channels,
            (1000, 2000, 1000, 2000, 1000, 1000, 1000, 1000),
        )
        self.assertAlmostEqual(command.wz, 1.0)
        self.assertAlmostEqual(command.vx, -1.0)
        self.assertAlmostEqual(command.vy, -1.0)

    def test_mode_switches(self):
        self.assertEqual(parse_frame(frame()).mode, 1)
        self.assertEqual(parse_frame(frame(1500, 1500, 1500, 1500, 1501)).mode, 2)
        self.assertEqual(parse_frame(frame(1500, 1500, 1500, 1500, 1000, 1501)).mode, 3)
        self.assertEqual(
            parse_frame(frame(1500, 1500, 1500, 1500, 1000, 1000, 1501)).mode, 4
        )
        self.assertEqual(
            parse_frame(frame(1500, 1500, 1500, 1500, 1000, 1000, 1000, 1501)).mode, 5
        )
        # A channel at 1500 µs counts as released; the first pressed switch wins.
        self.assertEqual(parse_frame(frame(1500, 1500, 1500, 1500, 1500)).mode, 1)
        self.assertEqual(
            parse_frame(frame(1500, 1500, 1500, 1500, 2000, 1000, 2000)).mode, 2
        )

    def test_stream_resync(self):
        stream = IbusStream()
        good = frame(1500, 1500, 2000, 1500)
        self.assertEqual(stream.feed(b"\x00\x01" + good[:10]), [])
        commands = stream.feed(good[10:] + good)
        self.assertEqual(len(commands), 2)
        self.assertAlmostEqual(commands[0].vx, 1.0)
        self.assertAlmostEqual(commands[1].vx, 1.0)
        # Frames with a broken header are skipped one byte at a time until the
        # next valid one, matching radio_node.cpp.
        self.assertEqual(stream.feed(frame(header=b"\x00\x00")), [])
        (command,) = stream.feed(good)
        self.assertAlmostEqual(command.vx, 1.0)
        self.assertIsNone(parse_frame(good[:31]))

    def test_receiver_over_serial(self):
        master, slave = pty.openpty()
        self.addCleanup(close_fd, slave)
        self.addCleanup(close_fd, master)
        radio = RadioReceiver()
        self.addCleanup(radio.close)
        radio.listen(os.ttyname(slave), 115200)
        self.assertTrue(radio.listening)
        self.assertIsNone(radio.poll(0.0))
        os.write(master, frame(1500, 1500, 2000, 1500, 1000, 2000))
        command = radio.poll(0.1)
        self.assertAlmostEqual(command.vx, 1.0)
        self.assertEqual(command.mode, 3)
        # Frames stop arriving: the command expires instead of latching.
        self.assertIsNone(radio.poll(10.0))
        # An unplugged device surfaces as an error rather than silence.
        os.close(master)
        with self.assertRaises(OSError):
            radio.poll(10.1)
        self.assertFalse(radio.listening)

    def test_baud_must_be_supported(self):
        master, slave = pty.openpty()
        self.addCleanup(close_fd, slave)
        self.addCleanup(close_fd, master)
        radio = RadioReceiver()
        self.addCleanup(radio.close)
        with self.assertRaises(ValueError):
            radio.listen(os.ttyname(slave), 4800)
