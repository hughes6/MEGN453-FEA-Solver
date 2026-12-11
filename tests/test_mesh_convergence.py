from types import SimpleNamespace
import unittest

import numpy as np

from src.mesh.mesh_convergence import converge_static


class TestMeshConvergence(unittest.TestCase):
    def study(self, samples, **options):
        history = iter(samples)

        def make_mesh(size):
            count, value = next(history)
            return SimpleNamespace(tetrahedra=np.empty((count, 4)), value=value)

        def setup(mesh):
            frame = SimpleNamespace(displacement=np.array([[mesh.value, 0, 0]]))
            return SimpleNamespace(static=lambda force: iter([frame])), None

        return converge_static(make_mesh, setup, 8, size_ratio=0.5, **options)

    def test_default_threshold_is_three_percent(self):
        result = self.study([(10, 100), (20, 104), (40, 106)], max_runs=4)
        self.assertTrue(result.converged)
        self.assertEqual(result.selected_size, 2)
        self.assertGreater(result.history[1].change_percent, 3)
        self.assertLess(result.history[2].change_percent, 3)

    def test_repeated_element_count_does_not_count_as_refinement(self):
        result = self.study([(10, 100), (10, 100), (8, 100)], max_runs=3)
        self.assertFalse(result.converged)
        self.assertIsNone(result.history[-1].change_percent)
        self.assertEqual(result.selected_size, 8)
