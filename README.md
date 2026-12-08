# MEGN453-FEA-Solver
Final Project for MEGN453

## Solver foundation

Install the dependencies with `python -m pip install -r requirements.txt`.
The Python entry points are in `fea_solver.py`. Run the solver checks with
`python -m unittest discover -s tests`.

- `read_gmsh` reads a Gmsh mesh with four-node tetrahedra and triangular
  boundaries. Use Gmsh physical volume tags for material assignments and
  physical surface tags for fixed and loaded regions. Use a length scale of
  0.001 for coordinates in millimeters.
- For `HolinkaMeshing` output, call `read_gmsh` with
  `boundary_groups="geometrical"` to select supports and loads on individual
  Gmsh surface patches. That branch exports the exterior as one physical
  group. Use the keys in `mesh.boundaries` for the current mesh. Material
  assignments still use physical volume tags.
- Create a `Solver` with the mesh, a default `Material` or a mapping from
  volume tags to materials, and the physical tags of fully fixed faces.
  Use SI units after import. Young's modulus is in pascals and density is
  in kilograms per cubic meter.
- Supply `initial_stress` when constructing a solver to start from a known
  element stress field. Pass six stress components in pascals per tetrahedron,
  in mesh cell order and using the component order below. That reference
  stress is held fixed as an input. Total stress includes the elastic stress
  increment from the computed displacement. Reported strain and strain
  energy describe the incremental displacement. This small-strain model
  does not include geometric stiffness from prestress.
- For a dynamic model meant to start in static equilibrium, the load at
  time zero must balance the reference stress on free degrees of freedom.
  Any imbalance creates initial acceleration. For a static load ramp, each
  frame is equilibrated with both the reference stress and that frame's load.
- `face_force` distributes a total XYZ force in newtons on a tagged
  exterior region. Add the resulting vectors for multiple loads.
- `static` yields frames at the requested load fractions.
  `dynamic` accepts a function of time returning a nodal force vector and
  yields frames in seconds. Dynamic runs start from rest and use implicit
  Newmark average acceleration (beta = 1/4, gamma = 1/2) with lumped mass.
  The solver chooses the timestep by comparing one full step with two half
  steps. It accepts the two-half-step result if displacement and velocity
  agree within tolerance and both half steps satisfy dynamic force balance
  on free degrees of freedom. It grows steps when the estimated error is low
  and retries rejected steps at half size. The default relative tolerance
  is 0.0001. The optional timestep argument caps the interval. Use that cap
  if loads contain short events that the start, midpoint, and end samples
  might miss. Each saved frame reports the accepted interval duration.
- Frames contain nodal displacement and reactions in mesh point order and
  element strain, stress, and von Mises stress in tetrahedron order. Tensor
  components are XX, YY, ZZ, XY, YZ, XZ. Strain uses engineering shear.
  Diagnostic element row numbers are zero-based positions in the imported
  tetrahedron array.
- Every returned frame includes `governing_checks` for equilibrium,
  kinematics, compatibility, the constitutive law, and boundary conditions.
  An invalid frame raises an error naming the failed checks. Equilibrium
  uses assembled forces from the total stress and includes inertia in
  dynamic runs. Compatibility compares compliance-derived incremental
  strain with the symmetric gradient of the shared nodal displacement
  field. This enforces compatibility in the discrete FE space. The
  boundary check uses prescribed fixed displacements and weak force balance
  with the assembled traction loads. The constitutive check uses the
  isothermal form of Hooke's law from the handout.
