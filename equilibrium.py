"""Independent 3D equilibrium verification for four-node tetrahedral FEA frames."""

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class EquilibriumReport:
    step: int
    axis: str
    value: float
    max_free_nodal_residual: float
    max_reaction_mismatch: float
    global_force_balance: np.ndarray
    global_moment_balance: np.ndarray
    reference_point: np.ndarray
    passed: bool


def compute_independent_internal_forces(
    mesh,
    stress: np.ndarray,
    reoriented_cells: np.ndarray | None = None,
) -> np.ndarray:
    """
    Independently integrates element Cauchy stress over tetrahedral volume
    without relying on Solver.stiffness or Solver._internal_force.
    """
    points = np.asarray(mesh.points, dtype=float)
    cells = (
        np.asarray(mesh.tetrahedra, dtype=int)
        if reoriented_cells is None
        else np.asarray(reoriented_cells, dtype=int)
    )
    stress = np.asarray(stress, dtype=float)

    num_nodes = len(points)
    num_cells = len(cells)

    if stress.shape != (num_cells, 6):
        raise ValueError(
            f"Expected stress shape ({num_cells}, 6), got {stress.shape}."
        )

    # Compute tetrahedral Jacobians and volumes directly from mesh coordinates
    corners = points[cells]
    jacobian = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
    determinant = np.linalg.det(jacobian)

    # Ensure positive orientation matches Solver's local reorientation
    cells_local = cells.copy()
    reversed_cells = determinant < 0
    if np.any(reversed_cells):
        cells_local[reversed_cells, 1:3] = cells_local[reversed_cells, 1:3][:, ::-1]
        jacobian[reversed_cells] = jacobian[reversed_cells][:, :, [1, 0, 2]]

    volume = np.abs(determinant) / 6.0

    # Linear tetrahedral shape function gradients in physical coordinates
    reference_gradients = np.array(
        [[-1.0, -1.0, -1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
    )
    dx, dy, dz = (reference_gradients @ np.linalg.inv(jacobian)).transpose(2, 0, 1)

    strain_displacement = np.zeros((num_cells, 6, 12), dtype=float)
    strain_displacement[:, 0, 0::3] = dx
    strain_displacement[:, 1, 1::3] = dy
    strain_displacement[:, 2, 2::3] = dz
    strain_displacement[:, 3, 0::3] = dy
    strain_displacement[:, 3, 1::3] = dx
    strain_displacement[:, 4, 1::3] = dz
    strain_displacement[:, 4, 2::3] = dy
    strain_displacement[:, 5, 0::3] = dz
    strain_displacement[:, 5, 2::3] = dx

    # f_int_e = integral(B^T * sigma) dV = (B^T * sigma) * Volume
    element_forces = (
        strain_displacement.transpose(0, 2, 1) @ stress[..., None]
    )[..., 0] * volume[:, None]

    dofs = (3 * cells_local[:, :, None] + np.arange(3)).reshape(-1, 12)
    internal_forces = np.zeros((num_nodes, 3), dtype=float)
    np.add.at(internal_forces.ravel(), dofs.ravel(), element_forces.ravel())

    return internal_forces


def verify_frame_equilibrium(
    solver,
    frame,
    applied_force: np.ndarray,
    *,
    inertia_force: np.ndarray | None = None,
    reference_point: np.ndarray | None = None,
    tolerance: float = 1e-7,
    verbose: bool = True,
) -> EquilibriumReport:
    """
    Audits a single Solver Frame for:
      1. Local nodal equilibrium on free DOFs
      2. Reaction force consistency on fixed DOFs
      3. Global 3D force balance (Sum Fx, Sum Fy, Sum Fz = 0)
      4. Global 3D moment balance (Sum Mx, Sum My, Sum Mz = 0)

    Note: For dynamic frames, pass inertia_force (N, 3) or flat (3N,) if non-zero,
    as inertia acts as an effective d'Alembert body force (-m * a).
    """
    points = np.asarray(solver.mesh.points, dtype=float)
    num_nodes = len(points)

    external_nodal = np.asarray(applied_force, dtype=float).reshape(num_nodes, 3)
    reactions_nodal = np.asarray(frame.reactions, dtype=float).reshape(num_nodes, 3)

    if inertia_force is None:
        inertia_nodal = np.zeros((num_nodes, 3), dtype=float)
    else:
        inertia_nodal = np.asarray(inertia_force, dtype=float).reshape(num_nodes, 3)

    # 1. Independently compute internal nodal forces from frame.stress
    internal_nodal = compute_independent_internal_forces(solver.mesh, frame.stress)

    # Dynamic/static nodal force balance: F_internal + F_inertia - F_external - R_support = 0
    # Note: In Solver._frame(), reactions[fixed] = (internal + inertia - force)[fixed]
    # Therefore, reaction force exerted BY the support ON the body is +reactions_nodal.
    nodal_residual = (
        internal_nodal + inertia_nodal - external_nodal - reactions_nodal
    ).ravel()

    max_free_residual = (
        float(np.max(np.abs(nodal_residual[solver.free])))
        if solver.free.size > 0
        else 0.0
    )

    # 2. Check that reactions on fixed DOFs match independent internal force integration
    max_reaction_mismatch = (
        float(np.max(np.abs(nodal_residual[solver.fixed])))
        if solver.fixed.size > 0
        else 0.0
    )

    # 3. Global 3D Force Balance: External Applied + Support Reactions - Inertia = 0
    total_nodal_loads = external_nodal + reactions_nodal - inertia_nodal
    global_force_balance = np.sum(total_nodal_loads, axis=0)

    # 4. Global 3D Moment Balance about reference_point: Sum((r_i - r_0) x F_i) = 0
    if reference_point is None:
        ref_pt = np.mean(points, axis=0)
    else:
        ref_pt = np.asarray(reference_point, dtype=float).reshape(3)

    lever_arms = points - ref_pt
    nodal_moments = np.cross(lever_arms, total_nodal_loads)
    global_moment_balance = np.sum(nodal_moments, axis=0)

    # Scale tolerance relative to peak force magnitude if loads are very large
    force_scale = max(1.0, float(np.max(np.abs(total_nodal_loads))))
    length_scale = max(1.0, float(np.max(np.linalg.norm(lever_arms, axis=1))))

    passed = bool(
        max_free_residual <= tolerance * force_scale
        and max_reaction_mismatch <= tolerance * force_scale
        and np.linalg.norm(global_force_balance) <= tolerance * force_scale
        and np.linalg.norm(global_moment_balance)
        <= tolerance * force_scale * length_scale
    )

    if verbose:
        print(
            f"=== Equilibrium Report (Step {frame.step} | {frame.axis}={frame.value:g}) ==="
        )
        print(f"Max Free-DOF Residual    : {max_free_residual:.3e}")
        print(f"Max Reaction Mismatch    : {max_reaction_mismatch:.3e}")
        print(
            f"Global Force Sum (X,Y,Z) : "
            f"[{global_force_balance[0]:.3e}, {global_force_balance[1]:.3e}, {global_force_balance[2]:.3e}]"
        )
        print(
            f"Global Moment Sum (X,Y,Z): "
            f"[{global_moment_balance[0]:.3e}, {global_moment_balance[1]:.3e}, {global_moment_balance[2]:.3e}]"
        )
        print(f"Status                   : {'PASSED' if passed else 'FAILED'}\n")

    return EquilibriumReport(
        step=frame.step,
        axis=frame.axis,
        value=frame.value,
        max_free_nodal_residual=max_free_residual,
        max_reaction_mismatch=max_reaction_mismatch,
        global_force_balance=global_force_balance,
        global_moment_balance=global_moment_balance,
        reference_point=ref_pt,
        passed=passed,
    )
