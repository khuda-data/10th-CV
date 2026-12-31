"""Run with python -m unittest discover -s tests."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from core import geometry as g

PAIRS = [v for v in vars(g).values() if isinstance(v, tuple) and len(v) == 2 and all(isinstance(i, int) for i in v)]


def face(seed):
    """Random but face-shaped points: right side at smaller x, forehead above chin."""
    rng = np.random.default_rng(seed)
    p = rng.uniform(80, 140, (478, 2))
    for i, (x, y) in {g.FOREHEAD: (112, 40), g.CHIN: (110, 190), g.NOSE_TIP: (105, 120), g.NOSE_BASE: (107, 130)}.items():
        p[i] = x, y
    for (r, l), (dx, y) in zip(PAIRS, [(45, 90), (15, 90), (30, 85), (30, 95), (32, 70), (22, 150), (50, 165), (65, 100)]):
        p[r], p[l] = (112 - dx, y), (112 + dx, y)
    return p + rng.normal(0, 3, p.shape)


def mirror(p, width=224):
    q = p.copy()
    q[:, 0] = width - q[:, 0]
    for r, l in PAIRS:
        q[[r, l]] = q[[l, r]]
    return q


class GeometryTests(unittest.TestCase):
    def test_mirror_gives_same_features(self):
        self.assertEqual(len(PAIRS), 8)
        for seed in range(50):
            for yaw in (-30, -7, 0, 12, 30):
                p = face(seed)
                a = list(g.extract_geom_features(p, yaw).values())
                np.testing.assert_allclose(a, list(g.extract_geom_features(mirror(p), -yaw).values()), atol=1e-9)
                # MediaPipe on a mirrored frame returns mirror(p); the caller still passes the person's own yaw
                np.testing.assert_allclose(a, list(g.extract_geom_features(mirror(p), yaw, True).values()), atol=1e-9)
        self.assertGreater(abs(np.subtract(a, list(g.extract_geom_features(mirror(p), yaw).values()))).max(), 1e-3)

    def test_sides_matter_and_size_and_roll_do_not(self):
        p = face(1)
        a, b = (np.array(list(g.extract_geom_features(p, y).values())) for y in (-25, 25))
        self.assertGreater(np.abs(a - b).max(), 1e-3)
        c, s = np.cos(.2), np.sin(.2)
        moved = p @ np.array([[c, s], [-s, c]]) * 1.7 + 30
        np.testing.assert_allclose(a, list(g.extract_geom_features(moved, -25).values()), atol=1e-9)

    def test_far_cheek_keeps_shrinking_past_the_nose(self):
        far = []
        for x in (90, 100, 110, 120):  # far edge of a left-turned face moves toward and past the nose tip (x = 105)
            p = face(1)
            p[g.NOSE_TIP], p[g.SIDE_OVAL[0]] = (105, 120), (x, 100)
            far.append(g.extract_geom_features(p, -40)["cheek_width_far"])
        self.assertEqual(far, sorted(far, reverse=True))

    def test_missing_yaw_is_an_error(self):
        with self.assertRaises(ValueError):
            g.extract_geom_features(face(1), float("nan"))

    def test_no_step_at_zero_yaw(self):
        p = face(2)
        a, b = (np.array(list(g.extract_geom_features(p, y).values())) for y in (-.01, .01))
        self.assertLess(np.abs(a - b).max(), 1e-3)

    def test_masks_are_shares_and_do_not_overlap(self):
        m = g.region_patch_masks(face(3))
        self.assertEqual((m.shape, m.dtype), ((3, 16, 16), np.float32))
        self.assertTrue((m >= 0).all() and (m.sum(0) <= 1 + 1e-6).all() and (m.sum((1, 2)) > 0).all())


if __name__ == "__main__":
    unittest.main()
