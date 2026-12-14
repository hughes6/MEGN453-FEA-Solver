"""Desktop workflow for static FEA and automatic STL mesh refinement."""

from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
import tkinter as tk
from tkinter import filedialog, ttk

import meshio
import numpy as np
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.collections import PolyCollection
from matplotlib.colors import ListedColormap
from matplotlib.figure import Figure
from matplotlib.ticker import EngFormatter
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

from src.mesh.mesh_convergence import DEFAULT_TOLERANCE_PERCENT, converge_stl
from src.solver.fea_solver import Material, Mesh, Solver


FACES = tuple(f"{axis} {end}" for axis in "XYZ" for end in ("min", "max"))
AXIS = {axis: i for i, axis in enumerate("XYZ")}
FACING = tuple(f"{sign}{axis}-facing side" for axis in "XYZ" for sign in "+-")
LENGTH_SCALES = {"mm": 0.001, "m": 1.0, "in": 0.0254}
DISPLACEMENT = "Maximum displacement (mm)"
DEFAULT_BEAM = Path(__file__).resolve().parents[2] / "stl" / "Simple_Beam.STL"
MODIFIED_BEAM = DEFAULT_BEAM.with_name("Modified_Beam.STL")


def _study_name(path, fixed_face):
    if path.absolute() in (DEFAULT_BEAM, MODIFIED_BEAM) and fixed_face in ("X min", "X max"):
        return "Cantilever beam study"
    return "Static study"


def _direction_vector(direction):
    vector = np.zeros(3)
    vector[AXIS[direction[1]]] = 1 if direction[0] == "+" else -1
    return vector


@dataclass(frozen=True)
class StaticStudy:
    path: Path
    units: str
    initial_size: float
    fixed_face: str
    loaded_face: str
    load_direction: str
    load_value: float
    load_type: str
    young_gpa: float
    poisson: float
    max_runs: int

    def run(self, on_step=None):
        if not self.path.is_file() or self.path.suffix.lower() != ".stl":
            raise ValueError("Select an existing STL file.")
        if not np.isfinite(self.load_value) or self.load_value <= 0:
            raise ValueError("Enter a positive load magnitude and select its direction.")
        material = Material(self.young_gpa * 1e9, self.poisson)
        material.stiffness()

        def setup(mesh):
            fixed = _face_tags(mesh, self.fixed_face)
            if self.loaded_face in FACING:
                faces, owners = _exterior_faces(mesh.tetrahedra)
                inside = mesh.points[mesh.tetrahedra[owners]].mean(axis=1)
                loaded = faces[_facing_patch(mesh.points, faces, self.loaded_face, inside)]
            else:
                loaded = np.concatenate([mesh.boundaries[tag]
                                         for tag in _face_tags(mesh, self.loaded_face)])
            fixed_triangles = {tuple(row) for tag in fixed
                               for row in np.sort(mesh.boundaries[tag], axis=1)}
            if any(tuple(row) in fixed_triangles for row in np.sort(loaded, axis=1)):
                raise ValueError("Choose different fixed and loaded faces.")
            tag = max(mesh.boundaries) + 1
            boundaries = {**mesh.boundaries, tag: loaded}
            solver = Solver(Mesh(mesh.points, mesh.tetrahedra, mesh.volume_tags, boundaries),
                            material, fixed)
            a, b, c = mesh.points[loaded].transpose(1, 0, 2)
            area = np.linalg.norm(np.cross(b - a, c - a), axis=1).sum() / 2
            total_force = (self.load_value * 1e6 * area if self.load_type == "Traction (MPa)"
                           else self.load_value)
            direction = _direction_vector(self.load_direction)
            return solver, solver.face_force(tag, total_force * direction)

        def measure(mesh, frame):
            return np.linalg.norm(frame.displacement, axis=1).max() * 1000

        return converge_stl(
            self.path, setup, self.initial_size, length_scale=LENGTH_SCALES[self.units],
            max_runs=self.max_runs, measure=measure, on_step=on_step,
        )


def _face_tags(mesh, face):
    tags = [tag for tag, triangles in mesh.boundaries.items()
            if np.all(_on_plane(mesh.points, triangles, face))]
    if not tags:
        raise ValueError(f"No planar exterior patch at {face}. For a curved load face, choose a "
                         "directional side and check the preview.")
    return tags


def _on_plane(points, triangles, face):
    axis, end = face.split()
    coordinates = points[:, AXIS[axis]]
    low, high = coordinates.min(), coordinates.max()
    plane = low if end == "min" else high
    tolerance = 1e-7 * max(np.ptp(points, axis=0))
    return np.all(np.abs(coordinates[triangles] - plane) <= tolerance, axis=1)


def _exterior_faces(tetrahedra):
    local_faces = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]]
    faces = tetrahedra[:, local_faces].reshape(-1, 3)
    _, index, count = np.unique(np.sort(faces, axis=1), axis=0,
                                return_index=True, return_counts=True)
    exterior = index[count == 1]
    return faces[exterior], exterior // 4


def _facing_patch(points, triangles, face, inside=None):
    """Select the largest edge-connected exterior region facing the requested axis."""
    a, b, c = points[triangles].transpose(1, 0, 2)
    normals = np.cross(b - a, c - a)
    if inside is None:
        # A closed STL may use either global winding direction.
        signed_volume = np.einsum("ij,ij->", a - points.mean(axis=0), normals)
        normals *= 1 if signed_volume >= 0 else -1
    else:
        inward = np.einsum("ij,ij->i", inside - (a + b + c) / 3, normals) > 0
        normals[inward] *= -1
    sizes = np.linalg.norm(normals, axis=1)
    direction = _direction_vector(face[:2])
    candidates = np.flatnonzero(normals @ direction > 1e-6 * sizes)
    if not candidates.size:
        raise ValueError(f"No exterior triangles found for {face}.")

    edges = triangles[candidates][:, [[0, 1], [1, 2], [2, 0]]].reshape(-1, 2)
    _, edge_ids = np.unique(np.sort(edges, axis=1), axis=0, return_inverse=True)
    incidence = coo_matrix((np.ones(len(edges)), (np.repeat(np.arange(len(candidates)), 3),
                                                 edge_ids))).tocsr()
    _, components = connected_components(incidence @ incidence.T, directed=False)
    total_areas = np.bincount(components, weights=sizes[candidates])
    mask = np.zeros(len(triangles), dtype=bool)
    mask[candidates[components == total_areas.argmax()]] = True
    return mask


def _draw_contour(figure, axes, xyz, faces, field, peak, maximum, units, *,
                  arrow=None, displacement=None, peak_node=None):
    """Render an orthographic contour that fits the available viewport."""
    preview = arrow is not None
    palette = ListedColormap(["#879bb6", "#36c7d6", "#ffad57"]) if preview else "turbo"
    surface = PolyCollection([], cmap=palette, edgecolors="none")
    surface.set_clim(0, maximum or 1)
    axes.add_collection(surface)
    marker, = axes.plot([], [], marker="o", color="#fdfcff", markeredgecolor="#13233c",
                        markeredgewidth=1.8, markersize=7, linestyle="none", zorder=3)
    axes.set_aspect("equal", adjustable="box")
    axes.set_axis_off()
    triad = figure.add_axes((0.025, 0.035, 0.15, 0.23), zorder=10)
    triad.set(xlim=(-1.35, 1.35), ylim=(-1.35, 1.35), aspect="equal")
    triad.set_axis_off()
    axis_indicators = [
        (triad.annotate("", xy=(0, 0), xytext=(0, 0),
                        arrowprops={"arrowstyle": "-|>", "color": color, "linewidth": 1.5,
                                    "shrinkA": 0, "shrinkB": 0}),
         triad.text(0, 0, label, color=color, weight="bold", ha="center", va="center"))
        for label, color in zip("XYZ", ("#ff746a", "#76db82", "#75baff"))
    ]
    triad.plot(0, 0, "o", color="#f5f8ff", markersize=3, zorder=4)
    if preview:
        indicator = axes.annotate("", xy=(0, 0), xytext=(0, 0), zorder=5,
                                  arrowprops={"arrowstyle": "-|>", "color": "#ffad57",
                                              "linewidth": 2.5, "mutation_scale": 23})
    else:
        legend = figure.add_axes((0.87, 0.23, 0.025, 0.56))
        colorbar = figure.colorbar(surface, cax=legend, format=EngFormatter(sep=""))
        colorbar.set_label(units, color="#e3ecfa")
        colorbar.ax.tick_params(colors="#e3ecfa", labelsize=9)
        colorbar.outline.set_edgecolor("#657897")

    center = (xyz.max(axis=0) + xyz.min(axis=0)) / 2
    centered = xyz - center
    fraction, exaggeration = 1.0, 1.0
    azimuth, elevation, zoom = -74.0, 23.0, 1.0
    cursor = None

    def render():
        az, el = np.deg2rad([azimuth, elevation])
        right = np.array([-np.sin(az), np.cos(az), 0])
        up = np.array([-np.cos(az) * np.sin(el), -np.sin(az) * np.sin(el), np.cos(el)])
        forward = np.cross(right, up)
        basis = np.column_stack((right, up))
        for (axis_arrow, axis_label), projected_axis in zip(axis_indicators, basis):
            axis_arrow.xy = projected_axis * 0.83
            axis_label.set_position(projected_axis * 1.15)
        geometry = centered if displacement is None else centered + fraction * exaggeration * displacement
        screen = geometry @ basis
        depth = (geometry @ forward)[faces].mean(axis=1)
        order = np.argsort(depth)
        surface.set_verts(screen[faces[order]])
        surface.set_array(field[order])
        bounds = screen
        if preview:
            start, end = (arrow - center) @ basis
            indicator.xy = end
            indicator.set_position(start)
            bounds = np.vstack((screen, start, end))
        else:
            x, y = (peak - center) @ basis if peak_node is None else screen[peak_node]
            marker.set_data([x], [y])
            if displacement is not None:
                bounds = np.vstack((centered @ basis, (centered + exaggeration * displacement) @ basis))
        lower, upper = bounds.min(axis=0), bounds.max(axis=0)
        mid = (upper + lower) / 2
        half = np.maximum((upper - lower) * 0.57, np.ptp(screen) * 0.02) / zoom
        axes.set_xlim(mid[0] - half[0], mid[0] + half[0])
        axes.set_ylim(mid[1] - half[1], mid[1] + half[1])
        figure.canvas.draw_idle()

    def press(event):
        nonlocal cursor
        if event.button == 1:
            cursor = event.x, event.y

    def release(event):
        nonlocal cursor
        cursor = None

    def rotate(event):
        nonlocal azimuth, elevation, cursor
        if cursor is not None and event.x is not None and event.y is not None:
            azimuth -= 0.45 * (event.x - cursor[0])
            elevation = np.clip(elevation + 0.45 * (event.y - cursor[1]), -89, 89)
            cursor = event.x, event.y
            render()

    def magnify(event):
        nonlocal zoom
        zoom = np.clip(zoom * 1.15**event.step, 0.45, 6)
        render()

    def reset():
        nonlocal azimuth, elevation, zoom
        azimuth, elevation, zoom = -74.0, 23.0, 1.0
        render()

    def set_deformation(value, scale):
        nonlocal fraction, exaggeration
        fraction, exaggeration = value, scale
        render()

    for event, callback in (("button_press_event", press), ("button_release_event", release),
                            ("motion_notify_event", rotate), ("scroll_event", magnify)):
        figure.canvas.mpl_connect(event, callback)
    render()
    return reset, set_deformation


class FEAApp:
    def __init__(self, root):
        self.root = root
        self.events = Queue()
        self.result = None
        self._plotted = set()
        self._surface = None
        self._preview_job = None
        self._preview_source = None
        root.title("FEA Solver")
        root.minsize(900, 670)
        root.geometry(f"{min(1420, root.winfo_screenwidth() - 70)}x"
                      f"{min(860, root.winfo_screenheight() - 110)}")
        root.columnconfigure(1, weight=1)
        root.rowconfigure(0, weight=1)

        inputs = self.inputs = ttk.LabelFrame(root, text="Static study", padding=12)
        inputs.grid(row=0, column=0, padx=(14, 8), pady=14, sticky="ns")
        inputs.columnconfigure(1, weight=1)
        self.values = {}
        self._field(inputs, "path", "STL file", str(DEFAULT_BEAM) if DEFAULT_BEAM.is_file() else "", 0, 0)
        ttk.Button(inputs, text="Browse…", command=self.browse).grid(row=1, column=1, sticky="e")
        fields = [
            ("units", "STL units", "mm", tuple(LENGTH_SCALES)),
            ("initial_size", "Initial mesh size (STL units)", "150", ()),
            ("fixed_face", "Fixed face (zero motion)", "X min", FACES),
            ("loaded_face", "Face receiving load", "Y max", FACES + FACING),
            ("load_type", "Load type", "Traction (MPa)", ("Traction (MPa)", "Total force (N)")),
            ("load_value", "Load magnitude", "0.001", ()),
            ("load_direction", "Force direction (global)", "-Y", tuple(s+a for a in "XYZ" for s in "+-")),
            ("young_gpa", "Young’s modulus (GPa)", "200", ()),
            ("poisson", "Poisson’s ratio", "0.3", ()),
            ("max_runs", "Maximum mesh runs", "6", ()),
        ]
        for index, (key, label, value, choices) in enumerate(fields):
            self._field(inputs, key, label, value, 2 + index, 0, choices)
        self.run_button = ttk.Button(inputs, text="Run study", command=self.start)
        self.run_button.grid(row=2 + len(fields), column=0, columnspan=2, sticky="ew", pady=(12, 0))
        ttk.Button(inputs, text="Preview supports and load", command=self.preview).grid(
            row=3 + len(fields), column=0, columnspan=2, sticky="ew", pady=(6, 0))

        results = ttk.LabelFrame(root, text="Results", padding=12)
        results.grid(row=0, column=1, padx=(0, 14), pady=14, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(1, weight=1)
        self.status = tk.StringVar(value="Select an STL and choose a mesh size to start.")
        ttk.Label(results, textvariable=self.status, wraplength=700).grid(row=0, column=0, sticky="w")
        self.tabs = ttk.Notebook(results)
        self.tabs.grid(row=1, column=0, sticky="nsew", pady=8)
        self.boundary_page = ttk.Frame(self.tabs)
        self.tabs.add(self.boundary_page, text="Boundary conditions")
        ttk.Label(self.boundary_page, text="Select an STL to preview the fixed face and applied load.",
                  padding=16).pack(anchor="nw")
        self.history_page = ttk.Frame(self.tabs)
        self.tabs.add(self.history_page, text="Mesh history")
        self.table = ttk.Treeview(self.history_page, columns=("size", "cells", "value", "change"),
                                  show="headings", height=6)
        for key, title in zip(("size", "cells", "value", "change"),
                              ("Target size", "Tetrahedra", DISPLACEMENT, "Change (%)")):
            self.table.heading(key, text=title)
            self.table.column(key, width=150, anchor="e")
        self.table.pack(fill="both", expand=True)
        self.plots = {}
        for name in ("von Mises stress", "Displacement", "Convergence plot"):
            page = ttk.Frame(self.tabs)
            self.tabs.add(page, text=name, state="disabled")
            self.plots[str(page)] = name, page
            if name == "von Mises stress":
                self.stress_page = page
        self.tabs.bind("<<NotebookTabChanged>>", self._plot_selected)
        self.summary = tk.StringVar()
        ttk.Label(results, textvariable=self.summary, wraplength=700).grid(row=2, column=0, sticky="w")
        for field in ("units", "fixed_face", "loaded_face", "load_type",
                      "load_value", "load_direction"):
            self.values[field].trace_add("write", self._schedule_preview)
        self.values["path"].trace_add("write", self._file_changed)
        self._schedule_preview()

    def _field(self, parent, key, label, value, row, column, choices=()):
        ttk.Label(parent, text=label).grid(row=row, column=column, sticky="w", padx=(0, 8), pady=3)
        variable = self.values[key] = tk.StringVar(value=value)
        if choices:
            widget = ttk.Combobox(parent, textvariable=variable, values=choices, width=19, state="readonly")
        else:
            widget = ttk.Entry(parent, textvariable=variable, width=19)
        widget.grid(row=row, column=column + 1, sticky="ew", pady=3)

    def browse(self):
        path = filedialog.askopenfilename(parent=self.root, filetypes=[("STL geometry", "*.stl *.STL")])
        if path:
            self.values["path"].set(path)
            self.preview()

    def _schedule_preview(self, *_):
        name = _study_name(Path(self.values["path"].get()), self.values["fixed_face"].get())
        self.inputs.configure(text=name)
        if self.result is not None:
            self.status.set("Boundary inputs changed. Run a new study to update the solver results.")
        if self._preview_job is not None:
            self.root.after_cancel(self._preview_job)
        self._preview_job = self.root.after(250, lambda: self.preview(reveal=False))

    def _file_changed(self, *_):
        path = Path(self.values["path"].get()).absolute()
        selected = self.values["loaded_face"].get()
        if path == MODIFIED_BEAM and selected == "Y max":
            self.values["loaded_face"].set("+Y-facing side")
        elif path == DEFAULT_BEAM and selected == "+Y-facing side":
            self.values["loaded_face"].set("Y max")
        self._schedule_preview()

    def preview(self, *, reveal=True):
        if self._preview_job is not None:
            self.root.after_cancel(self._preview_job)
            self._preview_job = None
        for widget in self.boundary_page.winfo_children():
            widget.destroy()
        try:
            path = Path(self.values["path"].get())
            if not path.is_file() or path.suffix.lower() != ".stl":
                raise ValueError("Select an existing STL file.")
            key = (path.resolve(), path.stat().st_mtime_ns)
            if self._preview_source is None or self._preview_source[0] != key:
                self._preview_source = (key, meshio.read(path, file_format="stl"))
            source = self._preview_source[1]
            xyz = source.points * LENGTH_SCALES[self.values["units"].get()] * 1000
            faces = source.cells_dict["triangle"]
            fixed_face = self.values["fixed_face"].get()
            loaded_face = self.values["loaded_face"].get()
            if fixed_face == loaded_face:
                raise ValueError("Choose different fixed and loaded faces.")
            fixed = _on_plane(xyz, faces, fixed_face)
            loaded = (_facing_patch(xyz, faces, loaded_face) if loaded_face in FACING
                      else _on_plane(xyz, faces, loaded_face))
            if not fixed.any() or not loaded.any():
                raise ValueError("The fixed face must be planar. For a curved load face, "
                                 "choose a directional side and check the preview.")
            load = float(self.values["load_value"].get())
            if not np.isfinite(load) or load <= 0:
                raise ValueError("Enter a positive load magnitude and select its direction.")
        except (OSError, ValueError, KeyError, meshio.ReadError) as error:
            message = f"Preview unavailable. {error}"
            ttk.Label(self.boundary_page, text=message, wraplength=550, padding=16).pack(anchor="nw")
            if reveal:
                self.tabs.select(self.boundary_page)
                self.status.set(message)
            return

        figure = Figure(figsize=(5, 4), dpi=100, facecolor="#15243b")
        canvas = FigureCanvasTkAgg(figure, master=self.boundary_page)
        axes = figure.add_axes((0.04, 0.08, 0.92, 0.75))
        direction = self.values["load_direction"].get()
        vector = _direction_vector(direction)
        target = xyz[faces[loaded]].mean(axis=(0, 1))
        offset = 0.18 * np.ptp(xyz, axis=0).max() * vector
        arrow = np.array([target - offset, target])
        field = fixed.astype(int) + 2 * loaded.astype(int)
        name = _study_name(path, fixed_face)
        figure.text(0.05, 0.94, f"{name} · Boundary conditions",
                    color="#f5f8ff", fontsize=17, weight="bold")
        figure.text(0.05, 0.88, f"Fixed: {fixed_face} · X, Y and Z locked", color="#36c7d6", fontsize=11)
        load_unit = "MPa" if self.values["load_type"].get() == "Traction (MPa)" else "N"
        figure.text(0.05, 0.83, f"Load: {loaded_face} · {load:g} {load_unit} toward {direction}",
                    color="#ffad57", fontsize=11)
        reset, _ = _draw_contour(figure, axes, xyz, faces, field, target, 2, "", arrow=arrow)
        self._view_controls(self.boundary_page, reset)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        if reveal:
            self.tabs.select(self.boundary_page)
            if self.result is None:
                self.status.set("Boundary preview updates as you change the supports and load.")

    def start(self):
        values = {key: field.get() for key, field in self.values.items()}
        try:
            values["path"] = Path(values["path"])
            for field in ("initial_size", "load_value", "young_gpa", "poisson"):
                values[field] = float(values[field])
            values["max_runs"] = int(values["max_runs"])
            study = StaticStudy(**values)
        except ValueError:
            self.status.set("Check the numeric inputs. Maximum mesh runs must be a whole number.")
            return
        self.result = None
        self.study = study
        self._plotted.clear()
        self._surface = None
        self.preview(reveal=False)
        self.tabs.select(self.history_page)
        for tab, (_, page) in self.plots.items():
            self.tabs.tab(tab, state="disabled")
            for widget in page.winfo_children():
                widget.destroy()
        self.table.delete(*self.table.get_children())
        self.summary.set("")
        self.status.set("Generating the first mesh and solving…")
        self.run_button.state(["disabled"])
        Thread(target=self._run, args=(study,), daemon=True).start()
        self.root.after(75, self._poll)

    def _view_controls(self, page, reset):
        controls = ttk.Frame(page, padding=(6, 4))
        controls.pack(side="bottom", fill="x")
        ttk.Label(controls, text="Drag to rotate  ·  Scroll to zoom").pack(side="left")
        ttk.Button(controls, text="Fit view", command=reset).pack(side="right")

    def _animation_controls(self, page, update):
        controls = ttk.Frame(page, padding=(6, 4))
        controls.pack(side="bottom", fill="x")
        load_fraction = tk.DoubleVar(value=1.0)
        scale = tk.StringVar(value="1")
        fraction_label = tk.StringVar(value="Static load: 100%")
        playing = False
        direction = 1
        scheduled = None
        selected_result = self.result

        def redraw(_value=None):
            fraction = load_fraction.get()
            fraction_label.set(f"Static load: {fraction:.0%}")
            update(fraction, float(scale.get()))

        def tick():
            nonlocal playing, direction, scheduled
            scheduled = None
            if self.result is not selected_result or not controls.winfo_exists():
                return
            if not playing:
                return
            if self.tabs.select() != str(page):
                playing = False
                button.configure(text="Play")
                return
            fraction = load_fraction.get() + direction * 0.045
            if fraction >= 1 or fraction <= 0:
                direction *= -1
            load_fraction.set(np.clip(fraction, 0, 1))
            redraw()
            scheduled = self.root.after(45, tick)

        def toggle():
            nonlocal playing, direction, scheduled
            playing = not playing
            button.configure(text="Pause" if playing else "Play")
            if playing:
                direction = 1
                if load_fraction.get() >= 1:
                    load_fraction.set(0)
                tick()
            elif scheduled is not None:
                self.root.after_cancel(scheduled)
                scheduled = None

        button = ttk.Button(controls, text="Play", command=toggle)
        button.pack(side="left")
        ttk.Label(controls, textvariable=fraction_label).pack(side="left", padx=8)
        ttk.Scale(controls, from_=0, to=1, variable=load_fraction, command=redraw).pack(
            side="left", fill="x", expand=True, padx=(0, 10))
        ttk.Label(controls, text="Deformation scale ×").pack(side="left")
        scale_picker = ttk.Combobox(controls, textvariable=scale, width=5, state="readonly",
                                    values=("0.1", "0.5", "1", "2", "5", "10", "100"))
        scale_picker.pack(side="left")
        scale_picker.bind("<<ComboboxSelected>>", redraw)

    def _run(self, study):
        try:
            result = study.run(on_step=lambda entry: self.events.put(("step", entry)))
        except Exception as error:
            self.events.put(("error", str(error)))
        else:
            self.events.put(("done", result))

    def _poll(self):
        while True:
            try:
                kind, payload = self.events.get_nowait()
            except Empty:
                self.root.after(75, self._poll)
                return
            if kind == "step":
                change = "—" if payload.change_percent is None else f"{payload.change_percent:.3f}"
                self.table.insert("", "end", values=(f"{payload.target_size:.5g}", f"{payload.elements:,}",
                                                       f"{payload.value:.6g}", change))
                self.status.set(f"Validated {payload.elements:,} tetrahedra. Checking mesh refinement…")
                continue
            self.run_button.state(["!disabled"])
            if kind == "error":
                self.status.set(f"Study failed. {payload}")
            else:
                self._show_result(payload)
            return

    def _show_result(self, result):
        self.result = result
        threshold = f"{DEFAULT_TOLERANCE_PERCENT:g}%"
        self.status.set(
            f"Solution valid. Equilibrium and compatibility passed. Mesh change below {threshold}."
            if result.converged else
            f"Solution valid on this mesh. Run limit reached before mesh change fell below {threshold}."
        )
        frame = result.frame
        displacement = np.linalg.norm(frame.displacement, axis=1).max() * 1000
        stress = frame.von_mises.max() / 1e6
        self.summary.set(
            f"Selected mesh: {result.selected.elements:,} tetrahedra at target size {result.selected_size:.5g}\n"
            f"Maximum displacement: {displacement:.6g} mm   |   Peak von Mises: {stress:.6g} MPa\n"
            f"Free force residual: {frame.free_residual:.3g} N   |   All five governing checks passed"
        )
        for tab in self.plots:
            self.tabs.tab(tab, state="normal")
        self.tabs.select(self.stress_page)

    def _plot_selected(self, event=None):
        tab = self.tabs.select()
        if self.result is None or tab not in self.plots or tab in self._plotted:
            return
        name, page = self.plots[tab]
        result = self.result
        figure = Figure(figsize=(5, 4), dpi=100)
        canvas = FigureCanvasTkAgg(figure, master=page)
        if name == "Convergence plot":
            figure.set_layout_engine("constrained")
            axes = figure.add_subplot()
            axes.plot([1 / step.target_size for step in result.history],
                      [step.value for step in result.history], "o-", color="#226f83",
                      linewidth=1.8, label="Refinement runs")
            axes.scatter(1 / result.selected_size, result.selected.value, marker="D",
                         color="#cc542d", zorder=3, label="Selected mesh")
            axes.set(xlabel=f"Reciprocal target element size, 1/h (1/{self.study.units})",
                     ylabel=DISPLACEMENT)
            axes.set_title(f"{_study_name(self.study.path, self.study.fixed_face)} | Mesh convergence",
                           loc="left", weight="bold")
            axes.grid(alpha=0.22)
            axes.legend(frameon=False)
        else:
            figure.set_facecolor("#15243b")
            axes = figure.add_axes((0.035, 0.08, 0.79, 0.76))
            mesh, frame = result.mesh, result.frame
            if self._surface is None:
                self._surface = _exterior_faces(mesh.tetrahedra)
            faces, owners = self._surface
            xyz = mesh.points * 1000
            if name == "von Mises stress":
                values = frame.von_mises / 1e6
                field = values[owners]
                peak = xyz[mesh.tetrahedra[values.argmax()]].mean(axis=0)
                units = "MPa"
                label = "Peak element"
            else:
                values = np.linalg.norm(frame.displacement, axis=1) * 1000
                field = values[faces].mean(axis=1)
                peak = xyz[values.argmax()]
                units = "mm"
                label = "Peak node"
            figure.text(0.045, 0.94, name, color="#f5f8ff", fontsize=17, weight="bold")
            deformed = name == "Displacement"
            shape = "Deformed shape · full-load colors" if deformed else "Undeformed"
            figure.text(0.045, 0.885, f"{label}  {values.max():,.4g} {units}  ·  {shape}",
                        color="#adc1dc", fontsize=10)
            reset, update = _draw_contour(
                figure, axes, xyz, faces, field, peak, values.max(), units,
                displacement=frame.displacement * 1000 if deformed else None,
                peak_node=values.argmax() if deformed else None,
            )
            self._view_controls(page, reset)
            if deformed:
                self._animation_controls(page, update)
        canvas.get_tk_widget().pack(fill="both", expand=True)
        canvas.draw()
        self._plotted.add(tab)


def main():
    window = tk.Tk()
    FEAApp(window)
    window.mainloop()
