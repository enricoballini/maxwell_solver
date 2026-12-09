import glob
import os
import sys

import numpy as np
from paraview import servermanager
from paraview.simple import (
    AssignViewToLayout,
    Clip,
    ColorBy,
    Contour,
    CreateLayout,
    CreateView,
    Delete,
    ExtractSurface,
    GetViews,
    Hide,
    SaveState,
    SetActiveView,
    Show,
    Text,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source, shown at the last time step. One tab per quantity, each with the line current,
# the boxes of the physical domain and of the PML, and axes in km (z = 0 at the ground surface); the grids are loaded but hidden.
# Tabs "Ex", "Ey": the field on the surface plane, viridis in 10 bins from the lowest to the highest value of the whole run.
# Tab "Conductivity": the ground with the PML, from the bottom of the grid up to the surface plane (z = 0), the south-west quarter (x and y below the middle of the grid)
# cut away to show the inside, coloured by sigma (x and y edges, log scale in 10 bins, vertical axis stretched). The x and y edges on the surface plane have the mean of the top layer and the air.
# The black lines mark where the PML starts, the padding is what lies outside them. The air (sigma = 0) is not drawn.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(case_folder))
from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
km = 1e3  # the snapshots are in V/m
tabs = [
    # tab, source colored on the plane, scalar bar title, value range, log scale
    ("Ex", "Ex", "Ex (V/km)", None, False),
    ("Ey", "Ey", "Ey (V/km)", None, False),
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
    hidden_names=["primal_grid", "dual_grid", "sigma"],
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


conductivity_view = CreateView("RenderView")
AssignViewToLayout(view=conductivity_view, layout=CreateLayout("Conductivity"), hint=0)
sigma_data = servermanager.Fetch(sources["sigma"])
spacing = sigma_data.GetSpacing()
ground_bounds = sources["sigma"].GetDataInformation().GetBounds()

cut = Clip(registrationName="sigma_cut", Input=sources["sigma"])
cut.ClipType = "Box"
cut.ClipType.UseReferenceBounds = 0
cut.ClipType.Position = [ground_bounds[0] - spacing[0], ground_bounds[2] - spacing[1], ground_bounds[4] - spacing[2]]
cut.ClipType.Length = [center[0] - ground_bounds[0] + spacing[0], center[1] - ground_bounds[2] + spacing[1], ground_bounds[5] - ground_bounds[4] + 2 * spacing[2]]
cut.Invert = 0
cut_display = Show(cut, conductivity_view)
ColorBy(cut_display, ("POINTS", "sigma", "X"))
cut_display.Ambient, cut_display.Diffuse = 1.0, 0.0

cut_surface = ExtractSurface(registrationName="sigma_cut_surface", Input=cut)
pml_start = Contour(registrationName="pml_start", Input=cut_surface, ContourBy=["POINTS", "pml"], Isosurfaces=[0.5])
pml_start_display = Show(pml_start, conductivity_view)
ColorBy(pml_start_display, None)
pml_start_display.AmbientColor = pml_start_display.DiffuseColor = [0.0, 0.0, 0.0]
pml_start_display.LineWidth = 4

horizontal_sigma = vtk_to_numpy(sigma_data.GetPointData().GetArray("sigma"))[:, 0]
positive_sigma = horizontal_sigma[horizontal_sigma > 0]
sigma_range = [10 ** np.floor(np.log10(positive_sigma.min())), 10 ** np.ceil(np.log10(positive_sigma.max()))]  # whole decades around the data
cut_display.SetScalarBarVisibility(conductivity_view, True)
sigma_bar = paraview_scene.set_color_scale(conductivity_view, "sigma", "sigma, x and y edges (S/m)", sigma_range, log_scale=True, bin_count=10)
sigma_bar.ScalarBarLength = 0.4
sigma_bar.TitleFontSize, sigma_bar.LabelFontSize = 16, 14

box_displays = [Show(sources[name], conductivity_view) for name in ("domain_box", "pml_outer_box")]
for box_display, color in zip(box_displays, ([1.0, 1.0, 1.0], [1.0, 1.0, 0.0])):
    ColorBy(box_display, None)
    box_display.AmbientColor = box_display.DiffuseColor = color
    box_display.LineWidth = 2

vertical_stretch = 4
for display in [cut_display, pml_start_display, *box_displays]:
    display.Scale = [1, 1, vertical_stretch]
conductivity_view.AxesGrid.DataScale = [1, 1, vertical_stretch]

legend = Text(
    registrationName="conductivity_legend",
    Text=f"black line, white box: physical domain\nyellow box: outer edge of the PML\ntop face (z = 0): mean of the top layer and the air\nvertical axis stretched {vertical_stretch} times",
)
legend_display = Show(legend, conductivity_view)
legend_display.WindowLocation = "Upper Left Corner"
legend_display.FontSize = 18

paraview_scene.label_axes(conductivity_view)
paraview_scene.set_camera(conductivity_view, center, np.add(center, np.multiply([0.0, -1.0, 1.2], bounds[3] - bounds[2])).tolist())

SetActiveView(first_view)
SaveState(os.path.join(folder, "fields.pvsm"))

# deleting the views releases their textures, otherwise VTK warns about leaked textures at exit
for each_view in list(GetViews()):
    Delete(each_view)
