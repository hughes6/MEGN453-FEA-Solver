#!/usr/bin/env python3
"""
stl_to_gmsh.py - Convert STL files into Gmsh meshes (.msh) using the Gmsh Python API.

Install:
    pip install gmsh

Usage examples:
    # Volume (tetrahedral) mesh from a closed STL, auto size
    python -m src.mesh.stl_to_gmsh part.stl

    # Several files, custom element sizes, output folder
    python -m src.mesh.stl_to_gmsh a.stl b.stl --min-size 0.5 --max-size 2.0 -o meshes/

    # Surface-only (triangle) remesh, no volume
    python -m src.mesh.stl_to_gmsh part.stl --surface-only

    # Other output formats (extension decides): .msh, .vtk, .unv, .inp, .med ...
    python -m src.mesh.stl_to_gmsh part.stl --format vtk

    # Open the Gmsh GUI afterwards to inspect
    python -m src.mesh.stl_to_gmsh part.stl --gui

Each input STL produces its own mesh file.
"""

import argparse
import math
import sys
from pathlib import Path

import gmsh


def stl_to_mesh(
    stl_path: Path,
    out_path: Path,
    min_size: float | None = None,
    max_size: float | None = None,
    angle: float = 40.0,
    surface_only: bool = False,
    algorithm_3d: int = 1,
    msh_version: float = 4.1,
    curvature_points: int = 0,
    show_gui: bool = False,
    verbose: bool = False,
) -> dict:
    """Mesh a single STL file and write it to out_path. Returns mesh stats."""
    gmsh.initialize(interruptible=False)
    try:
        gmsh.option.setNumber("General.Terminal", 1 if verbose else 0)
        gmsh.model.add(stl_path.stem)

        # 1. Load the STL as a discrete surface mesh
        gmsh.merge(str(stl_path))

        # 2. Split the triangulation into geometric surfaces by dihedral angle,
        #    then build a parametrization so it can be remeshed.
        gmsh.model.mesh.classifySurfaces(
            angle * math.pi / 180.0,   # edges sharper than this split surfaces
            True,                      # also create boundary curves
            True,                      # make surfaces parametrizable
            math.pi,                   # curve angle
        )
        gmsh.model.mesh.createGeometry()

        surfaces = gmsh.model.getEntities(2)
        if not surfaces:
            raise RuntimeError("No surfaces found - is the STL empty or invalid?")
        surf_tags = [s[1] for s in surfaces]

        # 3. Make a volume from the closed shell (unless surface-only)
        if not surface_only:
            loop = gmsh.model.geo.addSurfaceLoop(surf_tags)
            vol = gmsh.model.geo.addVolume([loop])
            gmsh.model.geo.synchronize()
            gmsh.model.addPhysicalGroup(3, [vol], name="volume")

        gmsh.model.addPhysicalGroup(2, surf_tags, name="surface")

        # 4. Mesh size controls
        bbox = gmsh.model.getBoundingBox(-1, -1)
        diag = math.dist(bbox[:3], bbox[3:])
        if max_size is None:
            max_size = diag / 20.0
        if min_size is None:
            min_size = max_size / 5.0
        gmsh.option.setNumber("Mesh.MeshSizeMin", min_size)
        gmsh.option.setNumber("Mesh.MeshSizeMax", max_size)
        if curvature_points > 0:
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", curvature_points)
        gmsh.option.setNumber("Mesh.Algorithm3D", algorithm_3d)  # 1 = Delaunay, 10 = HXT
        gmsh.option.setNumber("Mesh.MshFileVersion", msh_version)

        # 5. Generate the mesh
        gmsh.model.mesh.generate(2 if surface_only else 3)
        if not surface_only:
            gmsh.model.mesh.optimize("Netgen")

        # 6. Write (format chosen by file extension)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        gmsh.write(str(out_path))

        n_nodes = len(gmsh.model.mesh.getNodes()[0])
        n_tris = sum(len(t) for t in gmsh.model.mesh.getElementsByType(2)[:1])
        n_tets = sum(len(t) for t in gmsh.model.mesh.getElementsByType(4)[:1])

        if show_gui:
            gmsh.fltk.run()

        return {"nodes": n_nodes, "triangles": n_tris, "tets": n_tets}
    finally:
        gmsh.finalize()


def main() -> int:
    p = argparse.ArgumentParser(description="Convert STL files to Gmsh meshes.")
    p.add_argument("stl_files", nargs="+", type=Path, help="Input STL file(s)")
    p.add_argument("-o", "--output-dir", type=Path, default=None,
                   help="Output directory (default: next to each STL)")
    p.add_argument("--format", default="msh",
                   help="Output extension: msh, vtk, unv, inp, med, ... (default: msh)")
    p.add_argument("--min-size", type=float, default=None, help="Minimum element size")
    p.add_argument("--max-size", type=float, default=None, help="Maximum element size")
    p.add_argument("--angle", type=float, default=40.0,
                   help="Feature angle in degrees for surface splitting (default: 40)")
    p.add_argument("--surface-only", action="store_true",
                   help="Only produce a 2D triangle surface mesh")
    p.add_argument("--algo3d", type=int, default=1,
                   help="3D algorithm: 1=Delaunay, 4=Frontal, 7=MMG3D, 10=HXT (default: 1)")
    p.add_argument("--msh-version", type=float, default=4.1, choices=[2.2, 4.1],
                   help="MSH file version (default: 4.1)")
    p.add_argument("--curvature", type=int, default=0,
                   help="Elements per 2*pi of curvature (0 = off, try 12-20)")
    p.add_argument("--gui", action="store_true", help="Open Gmsh GUI after meshing")
    p.add_argument("-v", "--verbose", action="store_true", help="Show Gmsh log output")
    args = p.parse_args()

    failures = 0
    for stl in args.stl_files:
        if not stl.is_file():
            print(f"[skip] {stl}: file not found", file=sys.stderr)
            failures += 1
            continue

        out_dir = args.output_dir or stl.parent
        out = out_dir / f"{stl.stem}.{args.format.lstrip('.')}"
        try:
            stats = stl_to_mesh(
                stl, out,
                min_size=args.min_size, max_size=args.max_size,
                angle=args.angle, surface_only=args.surface_only,
                algorithm_3d=args.algo3d, msh_version=args.msh_version,
                curvature_points=args.curvature,
                show_gui=args.gui, verbose=args.verbose,
            )
            print(f"[ok]   {stl} -> {out}  "
                  f"({stats['nodes']} nodes, {stats['triangles']} tris, {stats['tets']} tets)")
        except Exception as exc:
            print(f"[fail] {stl}: {exc}", file=sys.stderr)
            failures += 1

    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
