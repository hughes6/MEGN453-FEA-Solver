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
- Create a `Solver` with the mesh, a default `Material` or a mapping from
  volume tags to materials, and the physical tags of fully fixed faces.
  Use SI units after import. Young's modulus is in pascals and density is
  in kilograms per cubic meter.
- `face_force` distributes a total XYZ force in newtons on a tagged
  exterior region. Add the resulting vectors for multiple loads.
- `static` yields frames at the requested load fractions.
  `dynamic` accepts a function of time returning a nodal force vector and
  yields frames in seconds. Dynamic runs start from rest and use one fixed
  timestep per run. The timestep is bounded using the maximum absolute
  row sum of the mass-scaled stiffness matrix.
- Frames contain nodal displacement and reactions in mesh point order and
  element strain, stress, and von Mises stress in tetrahedron order. Tensor
  components are XX, YY, ZZ, XY, YZ, XZ. Strain uses engineering shear.
  Diagnostic element row numbers are zero-based positions in the imported
  tetrahedron array.
