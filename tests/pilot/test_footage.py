"""Telemetry decoding and geometry of the video route, with made-up bytes and cameras."""
import struct
import unittest

import numpy as np

from tests.pilot import helpers  # noqa: F401
from pilot.footage import georef, mosaic, roof_check, telemetry


def varint(v):
    v &= 2 ** 64 - 1
    out = b""
    while True:
        out += bytes([v & 127 | (128 if v > 127 else 0)])
        v >>= 7
        if not v:
            return out


def msg(field, payload):
    return varint(field << 3 | 2) + varint(len(payload)) + payload


def number(field, v):
    return varint(field << 3) + varint(v)


def real(field, v, wide=True):
    return varint(field << 3 | (1 if wide else 5)) + struct.pack("<d" if wide else "<f", v)


def packet(lat=23.0, lon=119.0):
    place = msg(1, real(2, lat) + real(3, lon)) + number(2, 107798)
    gimbal = msg(2, number(1, -900) + number(3, 123))
    return msg(3, msg(2, msg(15, real(1, 2161.75, False))) + msg(4, msg(4, place) + msg(5, real(1, 3400.0, False))) + msg(5, gimbal))


class Telemetry(unittest.TestCase):
    def test_a_packet_is_read(self):
        got = telemetry.read_packet(packet(), lambda lon, lat: (lon * 1000, lat * 1000), (118990, 22990))
        self.assertEqual((got["x"], got["y"], got["altitude"], got["above_start"]), (10, 10, 107.798, 3.4))
        self.assertEqual((got["pitch"], got["yaw"], got["focal_px"]), (-90.0, 12.3, 2161.75))

    def test_missing_position_is_none_and_garbage_is_an_error(self):
        got = telemetry.read_packet(packet(0.0, 0.0), lambda lon, lat: (lon, lat), (0, 0))
        self.assertIsNone(got["x"])
        for bad in (b"\x00\x01", b"\x0a\xff", b"\xff" * 12, b"\x0b"):
            with self.assertRaises(ValueError):
                telemetry.decode(bad)


class Georef(unittest.TestCase):
    def test_similarity_is_recovered_in_spite_of_wrong_poses(self):
        rng = np.random.default_rng(0)
        a = rng.uniform(-1, 1, (60, 3))
        ang = 0.7
        r = np.array([[np.cos(ang), -np.sin(ang), 0], [np.sin(ang), np.cos(ang), 0], [0, 0, 1]])
        b = 40 * a @ r.T + (5, 6, 7) + rng.normal(0, 0.2, a.shape)
        b[:12] += 30
        s, got, t, ok = georef.robust_similarity(a, b)
        self.assertAlmostEqual(s, 40, delta=0.5)
        self.assertLess(np.abs(got - r).max(), 0.02)
        self.assertEqual(int(ok[:12].sum()), 0)

    def test_projection_straight_down(self):
        down = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]])
        u, v = georef.project([(0, 0, 0), (10, 0, 0), (0, 10, 0), (0, 0, 60), (500, 0, 0)], down, np.array([0, 0, 50.0]),
                              (1000, 960, 540, 0.0), (1920, 1080))
        self.assertEqual((u[0], v[0]), (960, 540))
        self.assertAlmostEqual(u[1], 1160)
        self.assertAlmostEqual(v[2], 340)
        self.assertTrue(np.isnan(u[3]) and np.isnan(u[4]))
        self.assertTrue(georef.looking_down(down[None])[0])


class Roofs(unittest.TestCase):
    """A flat grey street with one light roof, 12 m high, seen straight down from 50 m by four cameras."""
    DOWN, CAMERA, SIZE = np.array([[1.0, 0, 0], [0, -1, 0], [0, 0, -1]]), (800.0, 480.0, 270.0, 0.0), (960, 540)
    ROOF = [(0, 0), (12, 0), (12, 8), (0, 8), (0, 0)]

    def frames(self, move=(0.0, 0.0)):
        import cv2
        out = []
        for c in ((0, 0), (10, 2), (4, 10), (12, 9)):
            centre = np.array([*c, 50.0])
            img = np.full(self.SIZE[::-1], 90, np.uint8)
            top = np.array([(x + move[0], y + move[1], 12.0) for x, y in self.ROOF[:-1]])
            u, v = georef.project(top, self.DOWN, centre, self.CAMERA, (10 ** 6, 10 ** 6))
            cv2.fillPoly(img, [np.round(np.column_stack([u, v]) * 16).astype(np.int32)], 210, shift=4)
            out.append((self.DOWN, centre, self.CAMERA, img))
        return out

    def test_height_and_shift_of_a_roof(self):
        got = roof_check.locate(self.ROOF, 0.0, self.frames((0.6, -0.4)), self.SIZE, heights=(3, 25))
        # Cameras only 12 m apart: edges alone fix the height to about a metre. Heights are taken from points.
        self.assertAlmostEqual(got["height"], 12.0, delta=0.8)
        self.assertAlmostEqual(got["dx"], 0.6, delta=0.2)
        self.assertAlmostEqual(got["dy"], -0.4, delta=0.2)
        self.assertIsNone(roof_check.locate(self.ROOF, 0.0, self.frames()[:2], self.SIZE, heights=(3, 25)))  # too few views

    def test_main_level_of_points(self):
        import shapely
        rng = np.random.default_rng(0)
        flat = np.column_stack([rng.uniform(0, 12, 300), rng.uniform(0, 8, 300), 14 + rng.normal(0, 0.1, 300)])
        tank = np.column_stack([rng.uniform(5, 6, 60), rng.uniform(3, 4, 60), rng.uniform(15, 18, 60)])
        street = np.column_stack([rng.uniform(0, 12, 200), rng.uniform(0, 8, 200), 2 + rng.normal(0, 0.1, 200)])
        got = roof_check.cloud_height(shapely.box(0, 0, 12, 8), np.vstack([flat, tank, street]), 2.0)
        self.assertAlmostEqual(got["height"], 12.0, delta=0.15)
        self.assertIsNone(roof_check.cloud_height(shapely.box(50, 0, 62, 8), flat, 2.0))

    def test_the_ground_picture_forgets_what_moves(self):
        frames = [(r, c, k, np.dstack([img] * 3)) for r, c, k, img in self.frames()]
        frames[1][3][250:290, 460:500] = 255  # a car in one of four pictures
        patch = roof_check.Patch((-6, -6, -1, -1), 0, 0.1)
        img, count = mosaic.ground_mosaic(frames, patch, 0.0, self.SIZE)
        self.assertGreaterEqual(count.min(), 3)
        self.assertLess(abs(float(img.mean()) - 90), 3)


if __name__ == "__main__":
    unittest.main()
