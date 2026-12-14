"""Automate static mesh refinement for one fixed physical load case."""

from dataclasses import dataclass
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

from src.solver.fea_solver import Frame, Mesh, read_gmsh

DEFAULT_TOLERANCE_PERCENT = 3.0


@dataclass(frozen=True)
class RefinementStep:
    target_size: float
    elements: int
    value: float
    change_percent: float | None


@dataclass(frozen=True)
class ConvergenceResult:
    history: tuple[RefinementStep, ...]
    converged: bool
    selected: RefinementStep
    mesh: Mesh
    frame: Frame

    @property
    def selected_size(self):
        return self.selected.target_size


def converge_static(make_mesh, setup, initial_size, *, tolerance_percent=DEFAULT_TOLERANCE_PERCENT,
                    size_ratio=0.7, max_runs=6, measure=None, on_step=None):
    """Refine until a strictly finer mesh changes the monitored result by less than tolerance.

    make_mesh(size) returns a Mesh. setup(mesh) returns (Solver, nodal_force).
    measure(mesh, frame) returns a scalar and defaults to maximum nodal displacement.
    """
    if not np.isfinite(initial_size) or initial_size <= 0:
        raise ValueError("Initial mesh size must be positive and finite.")
    if not np.isfinite(tolerance_percent) or tolerance_percent <= 0:
        raise ValueError("Convergence tolerance must be positive and finite.")
    if not 0 < size_ratio < 1:
        raise ValueError("Mesh size ratio must be between zero and one.")
    if not isinstance(max_runs, (int, np.integer)) or max_runs < 2:
        raise ValueError("A study requires at least two mesh runs.")

    history = []
    reference = None
    converged = False
    size = initial_size
    for _ in range(max_runs):
        mesh = make_mesh(size)
        solver, force = setup(mesh)
        frame = next(solver.static(force))
        del solver
        value = float(np.linalg.norm(frame.displacement, axis=1).max()
                      if measure is None else measure(mesh, frame))
        if not np.isfinite(value):
            raise ValueError(f"Non-finite result at target mesh size {size:g}.")
        elements = len(mesh.tetrahedra)
        change = None
        if reference is not None and elements > reference.elements:
            scale = max(abs(value), abs(reference.value))
            change = 100 * abs(value - reference.value) / scale if scale else 0.0
            converged = change < tolerance_percent
        entry = RefinementStep(size, elements, value, change)
        history.append(entry)
        if reference is None or elements > reference.elements:
            reference = entry
            selected_mesh, selected_frame = mesh, frame
        if on_step is not None:
            on_step(entry)
        if converged:
            break
        size *= size_ratio
    return ConvergenceResult(tuple(history), converged, reference, selected_mesh, selected_frame)


def converge_stl(path, setup, initial_size, *, length_scale=1.0, **options):
    """Run a study using Gmsh. Mesh sizes are in the STL's coordinate units."""
    try:
        from .stl_to_gmsh import stl_to_mesh
    except ModuleNotFoundError as error:
        if error.name != "gmsh":
            raise
        launch = "& " if sys.platform == "win32" else ""
        raise RuntimeError(
            f'Gmsh is missing from the Python that launched this app: {sys.executable}. '
            f'Install from the project folder with {launch}"{sys.executable}" '
            "-m pip install -r requirements.txt, or relaunch using the project virtual environment."
        ) from error

    with TemporaryDirectory() as directory:
        output = Path(directory) / "refinement.msh"

        def make_mesh(size):
            stl_to_mesh(Path(path), output, min_size=size, max_size=size)
            return read_gmsh(output, length_scale, boundary_groups="geometrical")

        return converge_static(make_mesh, setup, initial_size, **options)
