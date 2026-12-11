import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from src.solver.fea_solver import Material, Mesh, Solver, read_gmsh


class TestSolver(unittest.TestCase):
    def setUp(self):
        self.mesh = Mesh(
            np.vstack((np.zeros(3), np.eye(3))),
            np.array([[0, 1, 2, 3]]),
            np.array([7]),
            {1: np.array([[0, 2, 3]]), 2: np.array([[1, 2, 3]])},
        )
        self.material = Material(60, 0, 24)

    def test_static_reactions_and_strain(self):
        solver = Solver(self.mesh, {7: self.material}, [1])
        force = solver.face_force(2, [3, 0, 0])
        half, full = solver.static(force, [0.5, 1.0])
        np.testing.assert_allclose(force.reshape(-1, 3).sum(axis=0), [3, 0, 0])
        np.testing.assert_allclose(full.displacement[1], [0.1, 0, 0])
        np.testing.assert_allclose(full.strain[0], [0.1, 0, 0, 0, 0, 0])
        np.testing.assert_allclose(full.von_mises, [6])
        np.testing.assert_allclose(full.reactions.sum(axis=0), [-3, 0, 0])
        np.testing.assert_allclose(half.displacement, 0.5 * full.displacement)
        self.assertLess(full.free_residual, 1e-12)
        self.assertTrue(full.governing_checks.passed)

    def test_initial_stress_contributes_to_equilibrium(self):
        initial = np.array([[6, 0, 0, 0, 0, 0]])
        solver = Solver(self.mesh, self.material, [1], initial_stress=initial)
        balancing_load = solver.face_force(2, [3, 0, 0])
        unloaded, balanced = solver.static(balancing_load, [0, 1])
        np.testing.assert_allclose(unloaded.displacement[1, 0], -0.1)
        np.testing.assert_allclose(unloaded.stress, 0, atol=1e-12)
        np.testing.assert_allclose(balanced.displacement, 0)
        np.testing.assert_allclose(balanced.stress, initial)
        frames = list(solver.dynamic(lambda _: balancing_load, 1))
        for frame in frames:
            np.testing.assert_allclose(frame.displacement, 0)
            np.testing.assert_allclose(frame.stress, initial)
            self.assertLess(frame.free_residual, 1e-12)
            self.assertTrue(frame.governing_checks.passed)

        released = list(solver.dynamic(lambda _: np.zeros(solver.size), 0.1))
        self.assertLess(released[-1].displacement[1, 0], 0)
        self.assertLess(released[-1].free_residual, 1e-12)

    def test_governing_checks_detect_inconsistent_stress_and_kinematics(self):
        solver = Solver(self.mesh, self.material, [1])
        zero = np.zeros(solver.size)
        checks = solver._governing_checks(
            zero, np.ones((1, 6)), np.ones((1, 6)), zero, zero, zero, zero
        )
        self.assertFalse(checks.kinematics)
        self.assertFalse(checks.compatibility)
        self.assertFalse(checks.constitutive)
        self.assertFalse(checks.passed)

    def test_invalid_frames_name_failed_governing_checks(self):
        solver = Solver(self.mesh, self.material, [1])
        zero = np.zeros(solver.size)
        force = solver.face_force(2, [3, 0, 0])
        with self.assertRaisesRegex(ValueError, "equilibrium"):
            solver._frame(0, "load_fraction", 1, zero, force, 0)
        translation = np.tile([0.1, 0, 0], len(self.mesh.points))
        with self.assertRaisesRegex(ValueError, "boundary_conditions"):
            solver._frame(0, "load_fraction", 1, translation, zero, 0)

    def test_affine_shear_on_skewed_tetrahedron(self):
        self.mesh.points[1:] += [[0, 0.2, 0.3], [0.4, 0, 0.1], [0.2, 0.1, 0]]
        solver = Solver(self.mesh, self.material, [])
        displacement = np.zeros_like(self.mesh.points)
        displacement[:, 0] = 0.01 * self.mesh.points[:, 1]
        u = displacement.ravel()
        frame = solver._frame(0, "load_fraction", 1, u, solver.stiffness @ u, 0)
        self.assertTrue(frame.governing_checks.passed)
        np.testing.assert_allclose(frame.strain, [[0, 0, 0, 0.01, 0, 0]], atol=1e-12)
        np.testing.assert_allclose(frame.stress, [[0, 0, 0, 0.3, 0, 0]], atol=1e-12)

    def test_dynamic_matches_undamped_step_response(self):
        solver = Solver(self.mesh, self.material, [1])
        force = solver.face_force(2, [3, 0, 0])
        duration = 0.5
        frames = list(solver.dynamic(lambda _: force, duration, 0.001, save_every=29))
        expected = 0.1 * (1 - np.cos(np.sqrt(10) * duration))
        self.assertEqual(frames[-1].value, duration)
        self.assertAlmostEqual(frames[-1].displacement[1, 0], expected, places=6)
        self.assertEqual(frames[0].kinetic_energy, 0)
        self.assertLess(frames[-1].free_residual, 1e-12)
        with self.assertRaisesRegex(ValueError, "positive and finite"):
            list(solver.dynamic(lambda _: force, duration, timestep=0))

    def test_adaptive_time_steps_balance_and_refine(self):
        solver = Solver(self.mesh, self.material, [1])
        force = solver.face_force(2, [3, 0, 0])
        ordinary = list(solver.dynamic(lambda _: force, 1))
        tight = list(solver.dynamic(lambda _: force, 1, rtol=1e-6))
        expected = 0.1 * (1 - np.cos(np.sqrt(10)))
        self.assertEqual(ordinary[-1].value, 1)
        self.assertGreater(len({frame.timestep for frame in ordinary[1:]}), 1)
        self.assertGreater(len(tight), len(ordinary))
        self.assertLess(abs(tight[-1].displacement[1, 0] - expected),
                        abs(ordinary[-1].displacement[1, 0] - expected))
        self.assertLess(max(frame.free_residual for frame in tight), 1e-12)

    def test_quiet_run_grows_past_old_explicit_limit(self):
        solver = Solver(self.mesh, self.material, [1])
        frames = list(solver.dynamic(lambda _: np.zeros(solver.size), 10))
        self.assertGreater(max(frame.timestep for frame in frames[1:]), 2 / np.sqrt(10))
        self.assertEqual(frames[-1].value, 10)

    def test_reversed_tetrahedron_and_degenerate_tetrahedron(self):
        self.mesh.tetrahedra[0, [1, 2]] = [2, 1]
        solver = Solver(self.mesh, self.material, [1])
        frame = next(solver.static(solver.face_force(2, [3, 0, 0])))
        np.testing.assert_allclose(frame.displacement[1], [0.1, 0, 0])
        self.mesh.points[3] = self.mesh.points[2]
        with self.assertRaisesRegex(ValueError, "Degenerate"):
            Solver(self.mesh, self.material, [1])

    def test_gmsh_import(self):
        try:
            import meshio
        except ImportError:
            self.skipTest("meshio is unavailable")
        with TemporaryDirectory() as directory:
            path = Path(directory) / "model.msh"
            meshio.write(
                path,
                meshio.Mesh(
                    self.mesh.points,
                    [("tetra", self.mesh.tetrahedra), ("triangle", self.mesh.boundaries[1])],
                    cell_data={"gmsh:physical": [[7], [1]], "gmsh:geometrical": [[1], [9]]},
                ),
                file_format="gmsh22",
                binary=False,
            )
            mesh = read_gmsh(path, length_scale=0.001)
            by_patch = read_gmsh(path, boundary_groups="geometrical")
        np.testing.assert_allclose(mesh.points, self.mesh.points * 0.001)
        np.testing.assert_array_equal(mesh.volume_tags, [7])
        np.testing.assert_array_equal(mesh.boundaries[1], self.mesh.boundaries[1])
        np.testing.assert_array_equal(by_patch.boundaries[9], self.mesh.boundaries[1])
        np.testing.assert_array_equal(by_patch.volume_tags, mesh.volume_tags)
