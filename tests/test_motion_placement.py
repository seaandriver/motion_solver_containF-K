"""运动求解器：建系与初始放置（M1 接口一致性的一部分）。"""

from __future__ import annotations

import math
import unittest

import numpy as np

from motion.placement import (
    AXIS_CHOICES,
    R_y,
    axis_vector,
    body_vertices,
    body_z_extent,
    build_pose_from,
    initial_centroid_position,
    rotation_to_z,
)
from tests.motion_helpers import get_model, write_cylinder


class TestRotation(unittest.TestCase):

    def test_rotation_y_sense(self) -> None:
        theta = 0.3
        R = R_y(theta)
        ex_image = R @ np.array([1.0, 0.0, 0.0])
        np.testing.assert_allclose(ex_image, [math.cos(theta), 0.0, -math.sin(theta)], atol=1e-15)
        self.assertLess(ex_image[2], 0.0)
        np.testing.assert_allclose(R @ np.array([0.0, 1.0, 0.0]), [0.0, 1.0, 0.0], atol=1e-15)

    def test_rotation_to_z(self) -> None:
        for axis in AXIS_CHOICES:
            with self.subTest(axis=axis):
                R = rotation_to_z(axis)
                np.testing.assert_allclose(R.T @ R, np.eye(3), atol=1e-12)
                self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)
                np.testing.assert_allclose(R @ axis_vector(axis), [0.0, 0.0, 1.0], atol=1e-12)

    def test_rotation_to_z_flip(self) -> None:
        R = rotation_to_z("z", flip=True)
        np.testing.assert_allclose(R @ axis_vector("z"), [0.0, 0.0, -1.0], atol=1e-12)
        self.assertAlmostEqual(float(np.linalg.det(R)), 1.0, places=12)


class TestPlacement(unittest.TestCase):

    def test_min_point_at_minus_draft(self) -> None:
        model = get_model()
        R_BG0 = rotation_to_z("z")
        draft = 0.075
        r_G0 = initial_centroid_position(model, draft, R_BG0)
        z_min, _ = body_z_extent(model, R_BG0)
        self.assertAlmostEqual(z_min + float(r_G0[2]), -draft, places=12)
        self.assertEqual(float(r_G0[0]), 0.0)
        self.assertEqual(float(r_G0[1]), 0.0)
        self.assertAlmostEqual(float(r_G0[2]), 0.0, places=12)

    def test_axis_x_object(self) -> None:
        path = write_cylinder(0.05, 0.15, name="cyl_axis_x.obj", segments=48, axis="x")
        model = get_model(path=path)
        R_BG0 = rotation_to_z("x")
        draft = 0.06
        r_G0 = initial_centroid_position(model, draft, R_BG0)
        z_min, z_max = body_z_extent(model, R_BG0)
        self.assertAlmostEqual(z_min + float(r_G0[2]), -draft, places=12)
        self.assertAlmostEqual(z_max - z_min, 0.15, places=9)

    def test_build_pose(self) -> None:
        model = get_model()
        R_BG0 = rotation_to_z("z")
        r_G0 = initial_centroid_position(model, 0.075, R_BG0)
        q = np.array([0.0123, -0.0456])
        pose = build_pose_from(q, r_G0, R_BG0)
        np.testing.assert_allclose(pose.r, r_G0 + np.array([0.0, 0.0, q[0]]), atol=1e-15)
        np.testing.assert_allclose(pose.R, R_y(q[1]) @ R_BG0, atol=1e-15)
        self.assertIsNone(pose.validate())

    def test_body_vertices_shape(self) -> None:
        model = get_model()
        verts = body_vertices(model)
        centroid = verts.mean(axis=0)
        self.assertLess(float(np.linalg.norm(centroid)), 0.01)


if __name__ == "__main__":
    unittest.main()
