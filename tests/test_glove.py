import json
import socket
import struct
import unittest

import mujoco as mj
import numpy as np

from hunter_sim.assets import DEFAULT_DEPLOY, DeployAssets
from hunter_sim.dexhand import DEXHAND_ROBOT
from hunter_sim.glove_pose import HandRetargeter, glove_directions
from hunter_sim.glove_stream import GloveReceiver, decode_frame
from hunter_sim.simulation import Simulation


def frame(sequence, *, header_sequence=None, **hands):
    body = json.dumps({"sequence": sequence, "version": 1, **hands}).encode()
    payload = b"\x11" + body
    crc = 0
    for byte in payload:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (7 if crc & 128 else 0)) & 255
    wire_sequence = sequence if header_sequence is None else header_sequence
    return (
        struct.pack("<2sIH", b"\xec\x01", wire_sequence, len(payload))
        + payload
        + bytes((crc, 0xCE))
    )


class GloveTests(unittest.TestCase):
    def test_udp_crc_and_sequence_wrap(self):
        rx = GloveReceiver()
        self.addCleanup(rx.close)
        rx.listen("UDP", 0, False)
        address = rx.server.getsockname()
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as tx:
            message = frame(0xFFFFFFFF)
            corrupt = bytearray(message)
            corrupt[-2] ^= 128
            for bad in (message[:-1], message * 2, corrupt):
                tx.sendto(bad, address)
            self.assertIsNone(rx.poll(0))
            # The demo uses the same header sequence on either side of JSON wrap.
            for seq in (0xFFFFFFFF, 0, 12, 6):
                tx.sendto(frame(seq, header_sequence=0xFFFFFFFF), address)
            self.assertEqual(rx.poll(1)["sequence"], 12)
            tx.sendto(frame(0), address)
            self.assertEqual(rx.poll(3)["sequence"], 0)

    def test_tcp_split_coalesced_reconnect(self):
        rx = GloveReceiver()
        self.addCleanup(rx.close)
        rx.listen("TCP", 0, False)
        address = rx.server.getsockname()
        first = frame(1)
        # A well-framed future document may contain the magic bytes in its header
        # sequence. Consume the entire envelope before looking for another frame.
        future = frame(7, header_sequence=0x01EC, version=99)
        with socket.create_connection(address) as tx:
            tx.sendall(b"noise" + first[:5])
            self.assertIsNone(rx.poll(0))
            tx.sendall(first[5:] + future + frame(2, header_sequence=99) + first[:15])
            self.assertEqual(rx.poll(0.1)["sequence"], 2)
        rx.poll(0.2)
        with socket.create_connection(address) as tx:
            tx.sendall(first)
            self.assertEqual(rx.poll(0.3)["sequence"], 1)

    def test_pose_to_actuators(self):
        sim = Simulation(DeployAssets(DEFAULT_DEPLOY, DEXHAND_ROBOT))
        reference = mj.MjData(sim.model)
        message = {}
        targets = {}
        for side in ("left", "right"):
            hand = HandRetargeter(sim.model, side)
            # Generate a different valid pose on each side using the actual robot.
            weight = 0.45 if side == "left" else 0.65
            expected = weight * hand.upper + 0.2 * hand.lower
            reference.qpos[hand.qpos] = expected
            mj.mj_kinematics(sim.model, reference)
            points = np.concatenate(
                (
                    reference.xanchor[hand.anchors],
                    reference.site_xpos[hand.tips, None, :],
                ),
                axis=1,
            )
            landmarks = np.vstack(
                (reference.body(f"{side}_hand_base_link").xpos, points.reshape(-1, 3))
            )
            # A rotated, translated and scaled glove must produce the same targets.
            landmarks = 1.2 * np.roll(landmarks, 1, axis=1) + [0.1, -0.3, 0.2]
            message[side] = {
                "enabled": True,
                "connected": True,
                "mediapipe": landmarks.tolist(),
            }
            targets[side] = (hand, expected)
        doc = decode_frame(frame(23, **message))
        for side, (hand, expected) in targets.items():
            directions = glove_directions(doc[side])
            for _ in range(8):
                sim.set_hand_targets(hand.targets(directions))
            actual = [sim.data.ctrl[sim.hand_actuators[name]] for name in hand.names]
            np.testing.assert_allclose(actual, expected, atol=0.015)
        sim.step(np.zeros(3))
        for hand, expected in targets.values():
            actual = [sim.data.ctrl[sim.hand_actuators[name]] for name in hand.names]
            np.testing.assert_allclose(actual, expected, atol=0.015)
        for bad in (None, [], [[0, 0, 0]] * 21, [[float("nan"), 0, 0]] * 21):
            self.assertIsNone(
                glove_directions({"enabled": True, "connected": True, "mediapipe": bad})
            )
        self.assertIsNone(glove_directions(dict(message["left"], connected=False)))
