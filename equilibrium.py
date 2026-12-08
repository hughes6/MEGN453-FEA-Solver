"""3D differential equilibrium verification matching Solver and Frame."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EquilibriumResult:
    step: int
    axis: str
    value: float
    nodal_stress: np.ndarray        # (N_nodes, 6): [xx, yy, zz, xy, yz, xz]
    eq_x: np.ndarray                # (N_cells,): d(sx)/dx + d(txy)/dy + d(txz)/dz + X
    eq_y: np.ndarray                # (N_cells,): d(txy)/dx + d(sy)/dy + d(tyz)/dz + Y
    eq_z: np.ndarray                # (N_cells,): d(txz)/dx + d(tyz)/dy + d(sz)/dz + Z
    residual_magnitude: np.ndarray  # (N_cells,): sqrt(eq_x^2 + eq_y^2 + eq_z^2)
    rms_residual: float
    max_residual: float
    passed: bool


def project_stress_to_nodes(solver, element_stress: np.ndarray) -> np.ndarray:
    """
    Projects constant per-element stresses (N_cells, 6) to mesh nodes (N_nodes, 6)
    via volume-weighted averaging so spatial derivatives can be computed.
    """
    stress = np.asarray(element_stress, dtype=float)
    num_nodes = len(solver.mesh.points)
    cells = solver.mesh.tetrahedra
    volumes = solver.volume[:, None]

    nodal_stress_sum = np.zeros((num_nodes, 6), dtype=float)
    nodal_volume_sum = np.zeros((num_nodes, 1), dtype=float)

    for corner in range(4):
        node_indices = cells[:, corner]
        np.add.at(nodal_stress_sum, node_indices, stress * volumes)
        np.add.at(nodal_volume_sum, node_indices, volumes)

    return nodal_stress_sum / nodal_volume_sum


def evaluate_equilibrium(
    solver,
    frame,
    body_force: tuple[float, float, float] | np.ndarray = (0.0, 0.0, 0.0),
    *,
    tolerance: float = 1e-3,
    verbose: bool = True,
) -> EquilibriumResult:
    """
    Evaluates the three 3D partial differential equilibrium equations from your notes
    on every tetrahedral element in a solved Frame:

      eq_x = d(sigma_x)/dx + d(tau_xy)/dy + d(tau_xz)/dz + X = 0
      eq_y = d(tau_xy)/dx  + d(sigma_y)/dy + d(tau_yz)/dz + Y = 0
      eq_z = d(tau_xz)/dx  + d(tau_yz)/dy + d(sigma_z)/dz + Z = 0

    Parameters
    ----------
    solver : Solver
        Your initialized Solver object.
    frame : Frame
        A Frame produced by solver.static(...) or solver.dynamic(...).
    body_force : array-like of shape (3,) or (N_cells, 3)
        Body force per unit volume [X, Y, Z] (e.g., [0.0, -rho * g, 0.0]).
    tolerance : float
        Pass/fail threshold for the volume-weighted RMS residual.
    """
    num_cells = len(solver.mesh.tetrahedra)

    # Parse body force per unit volume [X, Y, Z]
    bf = np.asarray(body_force, dtype=float)
    if bf.shape == (3,):
        X = np.full(num_cells, bf[0], dtype=float)
        Y = np.full(num_cells, bf[1], dtype=float)
        Z = np.full(num_cells, bf[2], dtype=float)
    elif bf.shape == (num_cells, 3):
        X, Y, Z = bf[:, 0], bf[:, 1], bf[:, 2]
    else:
        raise ValueError(f"Expected body_force shape (3,) or ({num_cells}, 3), got {bf.shape}.")

    # Step 1: Project element stresses to nodes -> shape (N_nodes, 6)
    nodal_stress = project_stress_to_nodes(solver, frame.stress)

    # Step 2: Gather corner nodal stresses for each tetrahedron -> shape (N_cells, 4, 6)
    # Component order from Solver: 0=xx, 1=yy, 2=zz, 3=xy, 4=yz, 5=xz
    corner_stress = nodal_stress[solver.mesh.tetrahedra]
    sigma_x = corner_stress[:, :, 0]
    sigma_y = corner_stress[:, :, 1]
    sigma_z = corner_stress[:, :, 2]
    tau_xy = corner_stress[:, :, 3]
    tau_yz = corner_stress[:, :, 4]
    tau_xz = corner_stress[:, :, 5]

    # Step 3: Extract physical shape function derivatives (dN/dx, dN/dy, dN/dz) from solver.b
    dN_dx = solver.b[:, 0, 0::3]  # shape (N_cells, 4)
    dN_dy = solver.b[:, 1, 1::3]  # shape (N_cells, 4)
    dN_dz = solver.b[:, 2, 2::3]  # shape (N_cells, 4)

    # Step 4: Compute each partial derivative term in your handwritten equations
    dsigma_x_dx = np.sum(dN_dx * sigma_x, axis=1)
    dtau_xy_dy = np.sum(dN_dy * tau_xy, axis=1)
    dtau_xz_dz = np.sum(dN_dz * tau_xz, axis=1)

    dtau_yx_dx = np.sum(dN_dx * tau_xy, axis=1)  # tau_yx = tau_xy
    dsigma_y_dy = np.sum(dN_dy * sigma_y, axis=1)
    dtau_yz_dz = np.sum(dN_dz * tau_yz, axis=1)

    dtau_zx_dx = np.sum(dN_dx * tau_xz, axis=1)  # tau_zx = tau_xz
    dtau_zy_dy = np.sum(dN_dy * tau_yz, axis=1)  # tau_zy = tau_yz
    dsigma_z_dz = np.sum(dN_dz * sigma_z, axis=1)

    # Step 5: Evaluate the 3 equilibrium equations
    eq_x = dsigma_x_dx + dtau_xy_dy + dtau_xz_dz + X
    eq_y = dtau_yx_dx + dsigma_y_dy + dtau_yz_dz + Y
    eq_z = dtau_zx_dx + dtau_zy_dy + dsigma_z_dz + Z

    residual_magnitude = np.sqrt(eq_x**2 + eq_y**2 + eq_z**2)
    rms_residual = float(
        np.sqrt(np.sum((residual_magnitude**2) * solver.volume) / np.sum(solver.volume))
    )
    max_residual = float(np.max(residual_magnitude))
    passed = bool(rms_residual <= tolerance)

    if verbose:
        print(f"=== Differential Equilibrium Check (Step {frame.step} | {frame.axis}={frame.value:g}) ===")
        print(f"RMS Equilibrium Residual : {rms_residual:.3e}")
        print(f"Max Element Residual     : {max_residual:.3e}")
        print(f"Status                   : {'PASSED' if passed else 'FAILED'}\n")

    return EquilibriumResult(
        step=frame.step,
        axis=frame.axis,
        value=frame.value,
        nodal_stress=nodal_stress,
        eq_x=eq_x,
        eq_y=eq_y,
        eq_z=eq_z,
        residual_magnitude=residual_magnitude,
        rms_residual=rms_residual,
        max_residual=max_residual,
        passed=passed,
    )
