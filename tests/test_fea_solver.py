import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from fea_solver import Material, Mesh, Solver, read_gmsh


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

    def test_dynamic_matches_undamped_step_response(self):
        solver = Solver(self.mesh, self.material, [1])
        force = solver.face_force(2, [3, 0, 0])
        duration = 0.5
        frames = list(solver.dynamic(lambda _: force, duration, 0.001, save_every=29))
        expected = 0.1 * (1 - np.cos(np.sqrt(10) * duration))
        self.assertEqual(frames[-1].value, duration)
        self.assertAlmostEqual(frames[-1].displacement[1, 0], expected, places=6)
        self.assertEqual(frames[0].kinetic_energy, 0)
        with self.assertRaisesRegex(ValueError, "stability limit"):
            list(solver.dynamic(lambda _: force, duration, timestep=1))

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
                    cell_data={"gmsh:physical": [[7], [1]], "gmsh:geometrical": [[1], [1]]},
                ),
                file_format="gmsh22",
                binary=False,
            )
            mesh = read_gmsh(path, length_scale=0.001)
        np.testing.assert_allclose(mesh.points, self.mesh.points * 0.001)
        np.testing.assert_array_equal(mesh.volume_tags, [7])
        np.testing.assert_array_equal(mesh.boundaries[1], self.mesh.boundaries[1])
