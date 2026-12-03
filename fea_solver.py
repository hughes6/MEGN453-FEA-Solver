"""Small-strain, isotropic linear elasticity for four-node tetrahedra."""

from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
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


def read_gmsh(path, length_scale=1.0):
    """Read Gmsh physical tags and convert coordinates to meters."""
    import meshio

    if not np.isfinite(length_scale) or length_scale <= 0:
        raise ValueError("Length scale must be positive and finite.")
    source = meshio.read(path)
    cells = source.cells_dict
    volumes = [block.type for block in source.cells if block.dim == 3]
    if not volumes or set(volumes) != {"tetra"}:
        raise ValueError("The mesh must contain only four-node tetrahedral volume elements.")
    tags = source.cell_data_dict.get("gmsh:physical", {})
    triangles = cells.get("triangle", np.empty((0, 3), dtype=int))
    surface_tags = tags.get("triangle", np.zeros(len(triangles), dtype=int))
    boundaries = {int(tag): triangles[surface_tags == tag] for tag in np.unique(surface_tags)}
    return Mesh(
        source.points * length_scale,
        cells["tetra"],
        tags.get("tetra", np.zeros(len(cells["tetra"]), dtype=int)),
        boundaries,
    )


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


class Solver:
    """Assemble a fixed mesh and solve with homogeneous displacement constraints."""

    def __init__(self, mesh, materials, fixed_regions):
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
        dx, dy, dz = (reference @ np.linalg.inv(jacobian)).transpose(2, 0, 1)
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

    def _frame(self, step, axis, value, u, force, inertia, dt=None, kinetic=None):
        strain = (self.b @ u[self.dofs, None])[..., 0]
        stress = (self.constitutive @ strain[..., None])[..., 0]
        xx, yy, zz, xy, yz, xz = stress.T
        von_mises = np.sqrt(0.5 * ((xx - yy)**2 + (yy - zz)**2 + (zz - xx)**2)
                            + 3 * (xy**2 + yz**2 + xz**2))
        internal = self.stiffness @ u
        balance = internal + inertia - force
        reactions = np.zeros(self.size)
        reactions[self.fixed] = balance[self.fixed]
        return Frame(step, axis, value, u.reshape(-1, 3).copy(), strain, stress,
                     von_mises, reactions.reshape(-1, 3),
                     float(np.linalg.norm(balance[self.free])), dt, kinetic,
                     float(0.5 * u @ internal))

    def static(self, force, fractions=(1.0,)):
        """Yield equilibrium frames for a proportional load ramp."""
        force = self._force(force)
        u = np.zeros(self.size)
        if self.free.size:
            stiffness = self.stiffness[self.free][:, self.free].tocsc()
            try:
                solve = factorized(stiffness)
                u[self.free] = solve(force[self.free])
            except RuntimeError as error:
                raise ValueError("Singular stiffness matrix. Check supports and connectivity.") from error
        for step, fraction in enumerate(fractions):
            if not np.isfinite(fraction):
                raise ValueError("Load fractions must be finite.")
            yield self._frame(step, "load_fraction", fraction, fraction * u, fraction * force, 0)

    def dynamic(self, force_at_time, duration, timestep=None, save_every=1):
        """Yield explicit central-difference frames from an initially resting mesh."""
        if not np.isfinite(duration) or duration <= 0:
            raise ValueError("Duration must be positive and finite.")
        if not isinstance(save_every, (int, np.integer)) or save_every < 1:
            raise ValueError("Save interval must be a positive number of steps.")
        if not np.isfinite(self.density).all() or np.any(self.density <= 0):
            raise ValueError("Dynamics requires positive finite density in every element.")
        mass = np.zeros(self.size)
        np.add.at(mass, self.dofs.ravel(), np.repeat(self.density * self.volume / 4, 12))
        limit = np.inf
        if self.free.size:
            inverse_root = 1 / np.sqrt(mass[self.free])
            scaled = self.stiffness[self.free][:, self.free].multiply(inverse_root[:, None])
            scaled = scaled.multiply(inverse_root[None, :])
            bound = np.asarray(abs(scaled).sum(axis=1)).max()
            limit = 2 / np.sqrt(bound)
        if timestep is None:
            timestep = min(duration, 0.8 * limit)
        if not np.isfinite(timestep) or not 0 < timestep < limit:
            raise ValueError(f"Timestep must be positive and below the stability limit {limit:g} s.")
        steps = int(np.ceil(duration / timestep))
        dt = duration / steps
        u = np.zeros(self.size)
        half_velocity = np.zeros(self.size)
        acceleration = np.zeros(self.size)
        for step in range(steps + 1):
            time = duration if step == steps else step * dt
            force = self._force(force_at_time(time))
            net = force - self.stiffness @ u
            acceleration[self.free] = net[self.free] / mass[self.free]
            if step == 0:
                half_velocity = -0.5 * dt * acceleration
            if step % save_every == 0 or step == steps:
                velocity = half_velocity + 0.5 * dt * acceleration
                kinetic = float(0.5 * (mass * velocity) @ velocity)
                yield self._frame(step, "time", time, u, force, mass * acceleration, dt, kinetic)
            half_velocity += dt * acceleration
            u += dt * half_velocity
