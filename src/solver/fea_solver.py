"""Small-strain isotropic elasticity for four-node tetrahedra."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import factorized


@dataclass(frozen=True)
class Material:
    young: float
    poisson: float
    density: float | None = None

    def stiffness(self):
        if not np.isfinite(self.young) or self.young <= 0 or not -1 < self.poisson < 0.5:
            raise ValueError("Material requires E > 0 and -1 < Poisson ratio < 0.5.")
        shear = self.young / (2 * (1 + self.poisson))
        lame = 2 * shear * self.poisson / (1 - 2 * self.poisson)
        matrix = np.diag([2 * shear] * 3 + [shear] * 3)
        matrix[:3, :3] += lame
        return matrix


@dataclass(frozen=True)
class Mesh:
    points: np.ndarray
    tetrahedra: np.ndarray
    volume_tags: np.ndarray
    boundaries: dict[int, np.ndarray]


def read_gmsh(path, length_scale=1.0, *, boundary_groups="physical"):
    """Read physical volume tags and group boundary triangles by the selected tags."""
    import meshio

    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("Length scale must be positive and finite.")
    if boundary_groups not in ("physical", "geometrical"):
        raise ValueError("Boundary groups must be 'physical' or 'geometrical'.")
    source = meshio.read(path)
    cells = source.cells_dict
    volumes = [block.type for block in source.cells if block.dim == 3]
    if not volumes or set(volumes) != {"tetra"}:
        raise ValueError("The mesh must contain only four-node tetrahedral volume elements.")
    tags = source.cell_data_dict.get("gmsh:physical", {})
    triangles = cells.get("triangle", np.empty((0, 3), dtype=int))
    surface_tags = source.cell_data_dict.get(f"gmsh:{boundary_groups}", {}).get("triangle")
    if surface_tags is None:
        if boundary_groups == "geometrical" and len(triangles):
            raise ValueError("The mesh does not have Gmsh geometrical triangle tags.")
        surface_tags = np.zeros(len(triangles), dtype=int)
    boundaries = {int(tag): triangles[surface_tags == tag] for tag in np.unique(surface_tags)}
    return Mesh(
        source.points * length_scale,
        cells["tetra"],
        tags.get("tetra", np.zeros(len(cells["tetra"]), dtype=int)),
        boundaries,
    )


@dataclass(frozen=True)
class GoverningChecks:
    equilibrium: bool
    kinematics: bool
    compatibility: bool
    constitutive: bool
    boundary_conditions: bool

    @property
    def passed(self):
        return all((self.equilibrium, self.kinematics, self.compatibility,
                    self.constitutive, self.boundary_conditions))


@dataclass(frozen=True)
class Frame:
    step: int
    axis: str
    value: float
    displacement: np.ndarray
    strain: np.ndarray
    stress: np.ndarray
    von_mises: np.ndarray
    reactions: np.ndarray
    free_residual: float
    timestep: float | None = None
    kinetic_energy: float | None = None
    strain_energy: float | None = None
    governing_checks: GoverningChecks | None = None


class Solver:
    """Assemble a fixed mesh and solve with homogeneous displacement constraints."""

    def __init__(self, mesh, materials, fixed_regions, *, initial_stress=None):
        self.mesh = mesh
        points = np.asarray(mesh.points, dtype=float)
        cells = np.asarray(mesh.tetrahedra)
        if points.ndim != 2 or points.shape[1] != 3 or not np.isfinite(points).all():
            raise ValueError("Mesh points must be finite XYZ coordinates.")
        if (cells.ndim != 2 or cells.shape[1] != 4 or not len(cells)
                or not np.issubdtype(cells.dtype, np.integer)
                or cells.min() < 0 or cells.max() >= len(points)):
            raise ValueError("Invalid tetrahedral connectivity.")
        if len(np.unique(cells)) != len(points):
            raise ValueError("Mesh contains nodes unused by the tetrahedra.")
        tags = np.asarray(mesh.volume_tags)
        if tags.shape != (len(cells),):
            raise ValueError("Assign one volume tag per tetrahedron.")
        if isinstance(materials, Material):
            assigned = [materials] * len(cells)
        else:
            missing = set(tags) - materials.keys()
            if missing:
                raise ValueError(f"Missing materials for volume tags {sorted(missing)}.")
            assigned = [materials[tag] for tag in tags]

        corners = points[cells]
        jacobian = (corners[:, 1:] - corners[:, :1]).transpose(0, 2, 1)
        determinant = np.linalg.det(jacobian)
        scales = np.linalg.norm(jacobian, axis=(1, 2))
        invalid = np.flatnonzero((scales == 0) | (np.abs(determinant) <= 1e-12 * scales**3))
        if invalid.size:
            raise ValueError(f"Degenerate tetrahedron at mesh row {invalid[0]}.")
        # Reorient reversed connectivity locally. The original mesh stays in file order.
        cells = cells.copy()
        reversed_cells = determinant < 0
        cells[reversed_cells, 1:3] = cells[reversed_cells, 1:3][:, ::-1]
        jacobian[reversed_cells] = jacobian[reversed_cells][:, :, [1, 0, 2]]
        self.volume = np.abs(determinant) / 6

        reference = np.array([[-1, -1, -1], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        self.shape_gradients = reference @ np.linalg.inv(jacobian)
        dx, dy, dz = self.shape_gradients.transpose(2, 0, 1)
        b = np.zeros((len(cells), 6, 12))
        # Engineering strain order: xx, yy, zz, xy, yz, xz.
        b[:, 0, 0::3], b[:, 1, 1::3], b[:, 2, 2::3] = dx, dy, dz
        b[:, 3, 0::3], b[:, 3, 1::3] = dy, dx
        b[:, 4, 1::3], b[:, 4, 2::3] = dz, dy
        b[:, 5, 0::3], b[:, 5, 2::3] = dz, dx
        self.b = b
        self.constitutive = np.stack([material.stiffness() for material in assigned])
        self.density = np.array([material.density for material in assigned], dtype=float)
        self.dofs = (3 * cells[:, :, None] + np.arange(3)).reshape(-1, 12)
        local = (b.transpose(0, 2, 1) @ self.constitutive @ b) * self.volume[:, None, None]
        rows = np.broadcast_to(self.dofs[:, :, None], local.shape)
        cols = np.broadcast_to(self.dofs[:, None, :], local.shape)
        self.size = 3 * len(points)
        stress_shape = (len(cells), 6)
        if initial_stress is None:
            self.initial_stress = np.zeros(stress_shape)
        else:
            self.initial_stress = np.array(initial_stress, dtype=float, copy=True)
            if self.initial_stress.shape != stress_shape or not np.isfinite(self.initial_stress).all():
                raise ValueError("Initial stress must contain six finite components per tetrahedron.")
        self.initial_stress.setflags(write=False)
        # Allow for cancellation when recovering a small increment from a large prestress.
        initial_elastic_strain = np.linalg.solve(
            self.constitutive, self.initial_stress[..., None]
        )[..., 0]
        self._prestress_roundoff = (
            8 * np.finfo(float).eps * np.linalg.norm(initial_elastic_strain, axis=1)
        )
        self.initial_internal_force = self._internal_force(self.initial_stress)
        self.stiffness = coo_matrix(
            (local.ravel(), (rows.ravel(), cols.ravel())), shape=(self.size, self.size)
        ).tocsr()
        faces = cells[:, [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]].reshape(-1, 3)
        unique_faces, counts = np.unique(np.sort(faces, axis=1), axis=0, return_counts=True)
        if np.any(counts > 2):
            raise ValueError("The volume mesh contains non-manifold tetrahedral faces.")
        self.exterior = {tuple(face) for face in unique_faces[counts == 1]}
        fixed_faces = [self._region(region) for region in fixed_regions]
        nodes = np.unique(np.concatenate(fixed_faces)) if fixed_faces else np.empty(0, dtype=int)
        self.fixed = (3 * nodes[:, None] + np.arange(3)).ravel()
        self.free = np.setdiff1d(np.arange(self.size), self.fixed)

    def _region(self, tag):
        faces = np.asarray(self.mesh.boundaries.get(tag, []))
        if (faces.ndim != 2 or faces.shape[1] != 3 or not len(faces)
                or not np.issubdtype(faces.dtype, np.integer)):
            raise ValueError(f"Boundary region {tag} has no valid triangles.")
        keys = {tuple(face) for face in np.sort(faces, axis=1)}
        if len(keys) != len(faces) or not keys <= self.exterior:
            raise ValueError(f"Boundary region {tag} has duplicate or non-exterior triangles.")
        return faces

    def face_force(self, region, total_force):
        """Return a flat nodal load vector from uniform traction on a region."""
        faces = self._region(region)
        vector = np.asarray(total_force, dtype=float)
        if vector.shape != (3,) or not np.isfinite(vector).all():
            raise ValueError("Total force must be a finite XYZ vector.")
        xyz = self.mesh.points[faces]
        area = np.linalg.norm(np.cross(xyz[:, 1] - xyz[:, 0], xyz[:, 2] - xyz[:, 0]), axis=1) / 2
        nodal = np.zeros((self.size // 3, 3))
        np.add.at(nodal, faces.ravel(), np.repeat(area / (3 * area.sum()), 3)[:, None] * vector)
        return nodal.ravel()

    def _force(self, values):
        force = np.asarray(values, dtype=float)
        if force.shape != (self.size,) or not np.isfinite(force).all():
            raise ValueError("Expected one finite force per degree of freedom.")
        return force

    def _internal_force(self, stress):
        element_force = (self.b.transpose(0, 2, 1) @ stress[..., None])[..., 0]
        assembled = np.zeros(self.size)
        np.add.at(assembled, self.dofs.ravel(), (self.volume[:, None] * element_force).ravel())
        return assembled

    def _element_fields(self, u):
        strain = (self.b @ u[self.dofs, None])[..., 0]
        stress = self.initial_stress + (self.constitutive @ strain[..., None])[..., 0]
        return strain, stress

    def _frame(self, step, axis, value, u, force, inertia, dt=None, kinetic=None):
        strain, stress = self._element_fields(u)
        xx, yy, zz, xy, yz, xz = stress.T
        von_mises = np.sqrt(0.5 * ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2)
                            + 3 * (xy**2 + yz**2 + xz**2))
        internal = self._internal_force(stress)
        balance = internal + inertia - force
        reactions = np.zeros(self.size)
        reactions[self.fixed] = balance[self.fixed]
        checks = self._governing_checks(u, strain, stress, internal, force, inertia, balance)
        if not checks.passed:
            failures = ", ".join(name for name, passed in vars(checks).items() if not passed)
            raise ValueError(f"Failed governing checks at {axis}={value:g}: {failures}.")
        return Frame(step, axis, value, u.reshape(-1, 3).copy(), strain, stress,
                     von_mises, reactions.reshape(-1, 3),
                     float(np.linalg.norm(balance[self.free])), dt, kinetic,
                     float(0.5 * u @ (self.stiffness @ u)), checks)

    def _governing_checks(self, u, strain, stress, internal, force, inertia, balance):
        # Independently form the symmetric displacement gradient. Off-diagonal
        # components use engineering shear to match the stored strain vectors.
        cell_u = u[self.dofs].reshape(-1, 4, 3)
        gradient = cell_u.transpose(0, 2, 1) @ self.shape_gradients
        shear = gradient + gradient.transpose(0, 2, 1)
        compatible = np.column_stack((np.diagonal(gradient, axis1=1, axis2=2),
                                      shear[:, 0, 1], shear[:, 1, 2], shear[:, 0, 2]))
        elastic_strain = np.linalg.solve(
            self.constitutive, (stress - self.initial_stress)[..., None]
        )[..., 0]
        strain_scale = np.max(np.abs(compatible), axis=1)
        strain_error = np.max(np.abs(elastic_strain - compatible), axis=1)
        strain_tolerance = 1e-12 + 1e-9 * strain_scale + self._prestress_roundoff
        reconstructed = (self.constitutive @ strain[..., None])[..., 0] + self.initial_stress
        free = self.free
        inertia = np.broadcast_to(inertia, force.shape)
        scale = max(np.linalg.norm(force[free]), np.linalg.norm(internal[free]),
                    np.linalg.norm(inertia[free]))
        weak_balance = bool(np.linalg.norm(balance[free]) <= 1e-12 + 1e-9 * scale)
        return GoverningChecks(
            equilibrium=weak_balance,
            kinematics=bool(np.allclose(strain, compatible, rtol=1e-9, atol=1e-12)),
            compatibility=bool(np.all(strain_error <= strain_tolerance)),
            constitutive=bool(np.allclose(stress, reconstructed, rtol=1e-9, atol=1e-9)),
            # The prescribed traction is represented by its assembled nodal load.
            boundary_conditions=bool(np.all(u[self.fixed] == 0)) and weak_balance,
        )

    def static(self, force, fractions=(1.0,)):
        """Yield equilibrium frames for a proportional load ramp."""
        force = self._force(force)
        u = np.zeros(self.size)
        offset = np.zeros(self.size)
        if self.free.size:
            stiffness = self.stiffness[self.free][:, self.free].tocsc()
            try:
                solve = factorized(stiffness)
                u[self.free] = solve(force[self.free])
                if np.any(self.initial_internal_force[self.free]):
                    offset[self.free] = solve(-self.initial_internal_force[self.free])
            except RuntimeError as error:
                raise ValueError("Singular stiffness matrix. Check supports and connectivity.") from error
        for step, fraction in enumerate(fractions):
            if not np.isfinite(fraction):
                raise ValueError("Load fractions must be finite.")
            displacement = offset + fraction * u
            load = fraction * force
            if self.free.size:
                # Refine the linear solve against the same stress forces checked
                # in the result frame, without relaxing equilibrium tolerances.
                for _ in range(3):
                    _, stress = self._element_fields(displacement)
                    internal = self._internal_force(stress)[self.free]
                    applied = load[self.free]
                    residual = applied - internal
                    scale = max(np.linalg.norm(applied), np.linalg.norm(internal))
                    if np.linalg.norm(residual) <= 1e-12 + 1e-9 * scale:
                        break
                    displacement[self.free] += solve(residual)
            yield self._frame(step, "load_fraction", fraction, displacement, load, 0)

    def dynamic(self, force_at_time, duration, timestep=None, save_every=1, *, rtol=1e-4):
        """Yield adaptive Newmark frames from rest. A timestep caps the trial size."""
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive and finite.")
        if not isinstance(save_every, (int, np.integer)) or save_every < 1:
            raise ValueError("Save interval must be a positive number of steps.")
        if not np.isfinite(self.density).all() or np.any(self.density <= 0):
            raise ValueError("Dynamics requires positive finite density in every element.")
        mass = np.zeros(self.size)
        np.add.at(mass, self.dofs.ravel(), np.repeat(self.density * self.volume / 4, 12))
        if timestep is not None and (not np.isfinite(timestep) or timestep <= 0):
            raise ValueError("Timestep must be positive and finite.")
        if not np.isfinite(rtol) or not 0 < rtol < 1:
            raise ValueError("Relative time integration tolerance must be between zero and one.")
        max_step = duration if timestep is None else min(timestep, duration)
        dt = min(duration / 20, max_step)
        free = self.free
        free_mass = mass[free]
        initial_internal = self.initial_internal_force[free]
        stiffness = self.stiffness[free][:, free]
        diagonal_mass = diags(free_mass, format="csc") if free.size else None

        @lru_cache(maxsize=4)
        def effective_solve(size):
            return factorized((diagonal_mass + 0.25 * size**2 * stiffness).tocsc())

        def advance(state, size, load):
            u, velocity, acceleration = state
            if not free.size:
                return state
            displacement_factor = 0.25 * size**2
            predicted_u = u + size * velocity + displacement_factor * acceleration
            next_acceleration = effective_solve(size)(load - stiffness @ predicted_u)
            return (
                predicted_u + displacement_factor * next_acceleration,
                velocity + 0.5 * size * (acceleration + next_acceleration),
                next_acceleration,
            )

        def balanced(state, load):
            internal = initial_internal + stiffness @ state[0]
            inertial = free_mass * state[2]
            residual = internal + inertial - load
            scale = max(np.linalg.norm(load), np.linalg.norm(internal), np.linalg.norm(inertial))
            return np.linalg.norm(residual) <= 1e-12 + 1e-9 * scale

        def error_ratio(old, coarse, fine, atol):
            scale = atol + rtol * max(np.linalg.norm(old, np.inf), np.linalg.norm(fine, np.inf))
            return np.linalg.norm(fine - coarse, np.inf) / (3 * scale)

        displacement = np.zeros(self.size)
        inertia = np.zeros(self.size)
        force = self._force(force_at_time(0.0))
        state = (np.zeros(free.size), np.zeros(free.size),
                 (force[free] - initial_internal) / free_mass)
        inertia[free] = free_mass * state[2]
        time = 0.0
        step = 0
        yield self._frame(step, "time", time, displacement, force, inertia, kinetic=0.0)
        while time < duration:
            remaining = duration - time
            size = min(dt, remaining)
            end = duration if size == remaining else time + size
            midpoint = time + size / 2
            if not time < midpoint < end:
                raise RuntimeError(f"Adaptive step fell below time resolution at {time:g} s.")
            force = self._force(force_at_time(end))
            mid_load = self._force(force_at_time(midpoint))[free]
            load = force[free]
            coarse = advance(state, size, load - initial_internal)
            middle = advance(state, size / 2, mid_load - initial_internal)
            fine = advance(middle, size / 2, load - initial_internal)
            error = 0.0
            if free.size:
                error = max(error_ratio(state[0], coarse[0], fine[0], 1e-10),
                            error_ratio(state[1], coarse[1], fine[1], 1e-9))
            if not (error <= 1 and balanced(middle, mid_load) and balanced(fine, load)):
                dt = size / 2
                continue

            state = fine
            time = end
            step += 1
            dt = min(2 * size, max_step) if error < 0.1 else size
            if step % save_every == 0 or time == duration:
                u, velocity, acceleration = state
                displacement[free] = u
                inertia[free] = free_mass * acceleration
                kinetic = float(0.5 * (free_mass * velocity) @ velocity)
                yield self._frame(
                    step, "time", time, displacement, force, inertia, size, kinetic
                )
