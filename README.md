# MEGN453-FEA-Solver
Final Project for MEGN453

## Download and run

Clone the repository or download and extract its ZIP from GitHub. Open a
terminal in the project root, where this README and `requirements.txt` are.
The app was tested with Python 3.12 and needs Tk for its desktop window.
Run `python -m tkinter` to check that your Python installation has Tk.

On Windows PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m src.gui
```

On macOS or Linux, use `python3 -m venv .venv` and replace
`.\.venv\Scripts\python.exe` in the other commands with `.venv/bin/python`.
If the Tk check fails, install Python with Tk support before launching.
If a study reports that Gmsh is missing, install the dependencies and launch
the app with the same Python executable, as shown above. Use the module
command `python -m src.gui` when the project's virtual environment is active.

## Set up an STL study

The app opens with the bundled **Cantilever beam study** selected when the
example STL is available. Browse to another file to run a different study.

1. Browse to a watertight STL of a solid, using any file location, and select
   its coordinate units. STL files do not carry units the app can use.
2. Enter a starting tetrahedral mesh size in those units. Select a planar
   fixed face at an axis-aligned extremum. For the loaded face, select an
   extremum or a directional side such as **+Y-facing side**. A directional
   side uses the largest edge-connected surface facing that direction and
   can follow a slope or curve. Use the preview to confirm the selected area.
3. Enter the material and either a total force in newtons or a uniform
   traction in MPa. Select the global load direction separately.
   The boundary preview updates when you change the setup. Cyan marks
   the face fixed in all three directions. Orange marks the loaded face
   and the arrow gives the force direction.
4. Click **Run study**. The app checks equilibrium, compatibility, and the
   other governing equations for every solution. It automatically compares
   maximum displacement across meshes using a 3% refinement threshold.
   The results report solution validity and mesh convergence separately.
5. The app opens the **von Mises stress** plot after solving. Use the
   **Displacement**, **Convergence plot**, and **Mesh history** tabs to see
   the other results. Drag a 3D plot to rotate the part and its global
   X/Y/Z indicator together. The stress view
   shows the undeformed exterior and marks the global peak element. In
   **Displacement**, click **Play** or drag the slider to inspect the
   static shape from zero to full load. The display scale defaults to 1×
   and can be changed without changing the solve or color values.
   The convergence plot shows maximum displacement in mm versus `1/h`,
   where `h` is the target element size in the selected STL units.

For the simple beam's side-loaded case, use millimeters, **X min** as the
fixed face, **Y max** as the loaded face, and **−Y** as the load direction.
For `stl/Modified_Beam.STL`, use **X min** as the fixed face and
**+Y-facing side** as the loaded face. The app suggests this loaded side
when switching from the simple beam's default `Y max`.
The fixed face still needs to be planar and axis-aligned.
If Gmsh fails to generate a volume, check that the STL has a closed shell.

For a quick test, select `stl/Simple_Beam.STL`, keep the default 150 mm mesh
size, use the side-loaded settings above, and leave the traction at its
default 0.001 MPa. The mesh history, stress, and displacement tabs should
populate after the study. Run the repository tests with
`.\.venv\Scripts\python.exe -m unittest discover -s tests -v` on Windows.

## Project layout

| Path | Contents |
|---|---|
| `src/mesh/` | STL-to-Gmsh mesher and automatic mesh refinement |
| `src/solver/` | Mesh reader, finite element solver, and equilibrium checks |
| `src/gui/` | Desktop study setup, boundary preview, and results plots |
| `stl/` | Example geometry |
| `tests/` | Solver and mesh convergence tests |
| `conners_prompt_history.txt` | Project chat usage log |

Append project-related prompts and responses to the chat usage log in
chronological order when using AI assistance. Keep earlier entries so the
log shows how the project evolved.

To generate a standalone Gmsh file without opening the app, run
`python -m src.mesh.stl_to_gmsh "path/to/part.stl"` with the project
environment's Python. The mesher writes the `.msh` next to the STL by default.

## Solver foundation

Import the solver API from `src.solver.fea_solver`.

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

## Automatic mesh convergence

Use `converge_stl(path, setup, initial_size, length_scale=...)` from
`src.mesh.mesh_convergence`
to generate and solve a sequence of finer tetrahedral meshes. For another
mesher, use `converge_static(make_mesh, setup, initial_size)`.
`setup(mesh)` returns a configured `Solver` and its nodal force vector.
Identify supports and loaded surfaces from the geometry of each mesh so the
physical load case stays the same when patch IDs change.

The default compares maximum nodal displacement and stops at the first
strictly finer mesh with a change below **3%**. The percentage uses the larger
absolute result as the denominator. Pass `measure(mesh, frame)` to track a
different scalar, such as mean tip displacement. Each new target is 70% of
the previous target and the default run limit is six meshes. These controls
are configurable as `tolerance_percent`, `size_ratio`, and `max_runs`.

The result includes the selected mesh, solver frame, target size, convergence
status, and history. If the limit is reached, the result reports failure to
converge and retains the mesh with the most elements. A repeated or lower
element count does not satisfy the stopping rule. Convergence applies to
the selected quantity only.
