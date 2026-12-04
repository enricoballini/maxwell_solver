import glob
import os
import sys

import numpy as np
from paraview.simple import (
    AssignViewToLayout,
    ColorBy,
    CreateLayout,
    CreateView,
    Hide,
    SaveState,
    Show,
)

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source, shown at the last time step. One tab per quantity, each with the line current,
# the boxes of the physical domain and of the PML, and axes in km (z = 0 at the ground surface); the grids are loaded but hidden.
# Tabs "Ex", "Ey": the field on the surface plane, viridis in 10 bins from the lowest to the highest value of the whole run.
# Tab "Conductivity": the conductivity of the top ground layer (log scale in 10 bins).

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(case_folder))
from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
km = 1e3  # the snapshots are in V/m
tabs = [
    # tab, source colored on the plane, scalar bar title, value range, log scale
    ("Ex", "Ex", "Ex (V/km)", None, False),
    ("Ey", "Ey", "Ey (V/km)", None, False),
    ("Conductivity", "sigma", "sigma (S/m)", [1e-3, 1e-1], True),  # whole decades around right_conductivity and left_conductivity of main.py
]
snapshots = [np.load(file) for file in sorted(glob.glob(os.path.join(case_folder, "results", "fields_*.npz")))]

first_view = CreateView("RenderView")
AssignViewToLayout(view=first_view, layout=CreateLayout(tabs[0][0]), hint=0)
sources, displays, last_time = paraview_scene.open_sources(
    first_view,
    folder,
    {
        "Ex": "Ex.pvd",
        "Ey": "Ey.pvd",
        "sigma": "sigma.vti",
        "line_current": "line_current.pvd",
        "primal_grid": "primal_grid.vtp",
        "dual_grid": "dual_grid.vtp",
        "domain_box": "domain_box.vtp",
        "pml_outer_box": "pml_outer_box.vtp",
    },
    hidden_names=["primal_grid", "dual_grid"],
)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
center = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0]

for tab_name, field_name, title, value_range, log_scale in tabs:
    if tab_name == tabs[0][0]:
        view = first_view
    else:
        view = CreateView("RenderView")
        AssignViewToLayout(view=view, layout=CreateLayout(tab_name), hint=0)
    for name in ("Ex", "Ey", "sigma"):
        if name != field_name:
            Hide(sources[name], view)
    if value_range is None:
        value_range = [min(s[field_name].min() for s in snapshots) * km, max(s[field_name].max() for s in snapshots) * km]
    field_display = Show(sources[field_name], view)
    ColorBy(field_display, ("POINTS", field_name))
    field_display.SetScalarBarVisibility(view, True)
    scalar_bar = paraview_scene.set_color_scale(view, field_name, title, value_range, log_scale=log_scale, bin_count=10)
    scalar_bar.TitleFontSize, scalar_bar.LabelFontSize = 16, 14

    for name in ("line_current", "domain_box", "pml_outer_box"):
        display = Show(sources[name], view)
        ColorBy(display, None)
        display.AmbientColor = display.DiffuseColor = [1.0, 1.0, 0.0] if name == "pml_outer_box" else [1.0, 1.0, 1.0]
        display.LineWidth = 3 if name == "line_current" else 2

    paraview_scene.label_axes(view)
    paraview_scene.set_camera(view, center, np.add(center, np.multiply([0.0, -1.0, 1.2], bounds[3] - bounds[2])).tolist())

SaveState(os.path.join(folder, "fields.pvsm"))
