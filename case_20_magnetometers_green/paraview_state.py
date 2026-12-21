import os
import sys
from pdb import set_trace as st
from typing import Any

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
    ExtractSubset,
    ExtractSurface,
    GetAnimationScene,
    GetColorTransferFunction,
    GetDisplayProperties,
    GetViews,
    Glyph,
    Threshold,
    ProgrammableSource,
    SaveState,
    SetActiveView,
    Show,
    Text,
    a3DText,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source; the state opens at the measurement time where the reference current is largest. Colour scales: viridis in 10 bins. Coordinates in km, z = 0 at the ground.
# Tab "Reference fields": E and B of the reference run (outline of the volume, white arrows giving the direction, horizontal slice on the first node plane with z >= 0:
# E at z = 0, B at z = 5 km, log scale), the reference sheet current (arrows on z = z0, length and colour |K|), the stations (white crosses),
# the center of the map projection, parallels and meridians. Loaded but hidden: the reconstructed fields and current, the Green's functions, the grids.
# Tab "Currents": reference (left) and reconstructed (right) sheet current seen from above, each with its own colour scale and arrow length, white arrows along K.
# Tab "Green's functions": |B| of the 9 Green's functions at z = 5 km seen from above, 9 panels placed like their splines on the map (x to the right, y upwards),
# at the first measurement time, the peak of their hat; one linear colour scale, white arrows along the horizontal direction of B. The time series of every Green's
# function are loaded as the sources green_NN_E, green_NN_B.
# Tab "Conductivity padding": the ground with the PML, from the bottom of the grid up to the surface plane (z = 0), the south-west quarter (x and y below the projection center)
# cut away to show the inside, coloured by sigma (x and y edges, log scale in 10 bins, vertical axis stretched). The x and y edges on the surface plane have the mean of the top layer and the air.
# The black lines mark where the PML starts, the padding is what lies outside them. The air (sigma = 0) is not drawn.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
sys.path.insert(0, os.path.dirname(case_folder))
import domain  # noqa: E402
import main  # noqa: E402

from utils import paraview_scene  # noqa: E402

graticule_height_above_fields = 10  # km, above the E slice (z = 0) and the B slice (z = 5 km)
graticule_label_size = 18  # km
color_bin_count = 10
title_size = 40  # km, height of the titles of the views seen from above
scalar_bar_room = 250  # km, free space on the right of a view with a scalar bar
current_arrow_stride = 5  # nodes between two arrows of a current or of a Green's function


def make_labels(
    name: str,
    labels: list[tuple[str, float, float]],
    size: float,
) -> Any:
    """One source with the texts of labels = [(text, x, y), ...] of height size (km).

    One source for all of them: every text source shown in a view is one more actor, and with 12 or more the offscreen renderer of pvbatch runs out of textures.
    """
    source = ProgrammableSource(registrationName=name)
    source.OutputDataSetType = "vtkPolyData"
    source.Script = f"""
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkFiltersGeneral import vtkTransformFilter
from vtkmodules.vtkRenderingFreeType import vtkVectorText

all_labels = vtkAppendPolyData()
for label_text, x, y in {labels!r}:
    vector_text = vtkVectorText()
    vector_text.SetText(label_text)
    placement = vtkTransform()
    placement.Translate(x, y, 0)
    placement.Scale({size}, {size}, {size})
    placed_label = vtkTransformFilter()
    placed_label.SetInputConnection(vector_text.GetOutputPort())
    placed_label.SetTransform(placement)
    placed_label.Update()
    all_labels.AddInputData(placed_label.GetOutput())
all_labels.Update()
output.ShallowCopy(all_labels.GetOutput())
"""
    return source


def show_graticule(target_view: Any, height: float) -> None:
    """Parallels and meridians with their labels in target_view, lifted by height (km) from the ground."""
    for source in (sources["graticule"], graticule_labels):
        display = Show(source, target_view)
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = [1.0, 1.0, 1.0]
        display.LineWidth = 2
        display.Translation = [0, 0, height]
    label_display = GetDisplayProperties(graticule_labels, target_view)
    label_display.Ambient, label_display.Diffuse = 1.0, 0.0


def show_stations(target_view: Any, height: float) -> None:
    """White crosses at the stations in target_view, lifted by height (km) from the ground."""
    display = Show(sources["stations"], target_view)
    display.ColorArrayName = ["POINTS", ""]
    display.AmbientColor = display.DiffuseColor = [1.0, 1.0, 1.0]
    display.Ambient, display.Diffuse = 1.0, 0.0
    display.LineWidth = 5
    display.Translation = [0, 0, height]


def add_title(
    target_view: Any,
    name: str,
    title: str,
    bounds: tuple[float, ...],
) -> None:
    """Title above the northern edge of the horizontal bounds. 3D text: with many 2D text actors pvbatch runs out of textures."""
    display = show_white(a3DText(registrationName=name, Text=title), target_view)
    display.Ambient, display.Diffuse = 1.0, 0.0
    display.Scale = [title_size, title_size, title_size]
    display.Translation = [bounds[0], bounds[3] + title_size / 2, 0]


def add_plane_arrows(name: str, source: Any, array_name: str) -> Any:
    """Arrows of array_name every current_arrow_stride nodes of a source that is one horizontal node plane."""
    coarse = ExtractSubset(registrationName=f"{name}_every_nth_node", Input=source)
    coarse.UpdatePipeline()
    extent = coarse.GetDataInformation().GetExtent()
    coarse.VOI = list(extent)
    coarse.SampleRateI = coarse.SampleRateJ = current_arrow_stride
    arrows = Glyph(registrationName=f"{name}_arrows", Input=coarse, GlyphType="Arrow")
    arrows.GlyphMode = "All Points"
    arrows.OrientationArray = ["POINTS", array_name]
    arrows.ScaleArray = ["POINTS", "No scale array"]
    return arrows


def show_white(source: Any, target_view: Any) -> Any:
    display = Show(source, target_view)
    display.ColorArrayName = ["POINTS", ""]
    display.AmbientColor = display.DiffuseColor = [1.0, 1.0, 1.0]
    return display


def look_from_above(
    target_view: Any,
    bounds: tuple[float, ...],
    room_on_the_right: float,
) -> None:
    """Parallel projection from the top, x to the right and y upwards, fitted to the horizontal bounds and the title.

    room_on_the_right (km): space left free for a scalar bar.
    """
    center = [(bounds[0] + bounds[1] + room_on_the_right) / 2, (bounds[2] + bounds[3] + 2 * title_size) / 2]
    target_view.InteractionMode = "2D"
    target_view.CameraParallelProjection = 1
    target_view.CameraFocalPoint = [*center, 0]
    target_view.CameraPosition = [*center, 10_000]
    target_view.CameraViewUp = [0, 1, 0]
    target_view.CameraParallelScale = 0.7 * (bounds[3] - bounds[2] + 2 * title_size)
    target_view.OrientationAxesVisibility = 0


folder = os.path.join(case_folder, "results", "paraview")
shape_count = main.spline_count_x * main.spline_count_y
green_names = [f"green_{shape_index:02d}" for shape_index in range(shape_count)]
file_names = {
    "reference_E": "reference_E.pvd",
    "reference_B": "reference_B.pvd",
    "reference_current": "reference_current.pvd",
    "reconstructed_E": "reconstructed_E.pvd",
    "reconstructed_B": "reconstructed_B.pvd",
    "reconstructed_current": "reconstructed_current.pvd",
    **{f"{name}_{field}": f"{name}_{field}.pvd" for name in green_names for field in "EB"},
    "green_panels": "green_panels.vti",
    "green_panels_lines": "green_panels_lines.vtp",
    "stations": "stations.vtp",
    "sigma": "sigma.vti",
    "primal_grid": "primal_grid.vtp",
    "dual_grid": "dual_grid.vtp",
    "physical_domain_box": "physical_domain_box.vtp",
    "pml_outer_box": "pml_outer_box.vtp",
    "projection_center": "projection_center.vtp",
    "graticule": "graticule.vtp",
}
view = CreateView("RenderView")
AssignViewToLayout(view=view, layout=CreateLayout("Reference fields"), hint=0)
sources, displays, _ = paraview_scene.open_sources(
    view,
    folder,
    file_names,
    hidden_names=[name for name in file_names if name.startswith(("reconstructed_", "green_"))] + ["primal_grid", "dual_grid", "reference_current", "stations"],
)
measurement_times = list(sources["reference_B"].TimestepValues)
largest_current_per_time = []
for time in measurement_times:
    sources["reference_current"].UpdatePipeline(time)
    current = vtk_to_numpy(servermanager.Fetch(sources["reference_current"]).GetPointData().GetArray("reference_current"))
    largest_current_per_time.append(np.linalg.norm(current, axis=1).max())
peak_time = measurement_times[int(np.argmax(largest_current_per_time))]
GetAnimationScene().AnimationTime = peak_time

for field, unit in [("E", "V/km"), ("B", "nT")]:
    source = sources[f"reference_{field}"]
    source.UpdatePipeline(peak_time)
    data = servermanager.Fetch(source)
    magnitude = np.linalg.norm(vtk_to_numpy(data.GetPointData().GetArray(field)), axis=1)
    bounds = data.GetBounds()
    first_node_in_air = data.GetOrigin()[2] + np.ceil(-data.GetOrigin()[2] / data.GetSpacing()[2]) * data.GetSpacing()[2]
    paraview_scene.show_slice(view, source, field, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, first_node_in_air], [0, 0, 1])
    paraview_scene.set_color_scale(view, field, f"|{field}| ({unit})", np.percentile(magnitude[magnitude > 0], [1, 99]), log_scale=True, bin_count=color_bin_count)
    paraview_scene.add_arrows(view, source, field, "No scale array", scale_factor=15, maximum_sample_count=1000)


def array_magnitudes(source: Any, array_name: str, times: list[float]) -> np.ndarray:
    """|array_name| of source at all its points and the given times, one array."""
    magnitudes = []
    for time in times:
        source.UpdatePipeline(time)
        values = vtk_to_numpy(servermanager.Fetch(source).GetPointData().GetArray(array_name))
        magnitudes.append(np.linalg.norm(values, axis=1))
    return np.concatenate(magnitudes)


current_names = ["reference_current", "reconstructed_current"]
largest_current = {name: array_magnitudes(sources[name], name, [peak_time]).max() for name in current_names}
arrow_spacing = current_arrow_stride * domain.cell_size / 1e3  # km

reference_arrows = add_plane_arrows("reference_current_3d", sources["reference_current"], "reference_current")
reference_arrows.ScaleArray = ["POINTS", "reference_current"]
reference_arrows.VectorScaleMode = "Scale by Magnitude"
reference_arrows.ScaleFactor = arrow_spacing / largest_current["reference_current"]
arrows_display = Show(reference_arrows, view)
ColorBy(arrows_display, ("POINTS", "reference_current", "Magnitude"))
arrows_display.SetScalarBarVisibility(view, True)
paraview_scene.set_color_scale(view, "reference_current", "|K| reference (A/m)", [0.0, largest_current["reference_current"]], log_scale=False, bin_count=color_bin_count)

show_stations(view, graticule_height_above_fields)
GetColorTransferFunction("pml").ApplyPreset("Viridis", True)

displays["projection_center"].LineWidth = 4
displays["projection_center"].AmbientColor = displays["projection_center"].DiffuseColor = [1.0, 1.0, 1.0]
center_bounds = sources["projection_center"].GetDataInformation().GetBounds()
label = a3DText(
    registrationName="projection_center_label",
    Text=f"{main.projection_center_latitude} N, {main.projection_center_longitude} E",
)
label_display = Show(label, view)
label_display.Scale = [24, 24, 24]
label_display.AmbientColor = label_display.DiffuseColor = [1.0, 1.0, 1.0]
label_display.Ambient, label_display.Diffuse = 1.0, 0.0
label_display.Orientation = [90, 0, 0]
label_display.Translation = [center_bounds[0], center_bounds[2], center_bounds[5] + 15]

graticule_data = servermanager.Fetch(sources["graticule"])
graticule_points = vtk_to_numpy(graticule_data.GetPoints().GetData())
first_point_of_line = vtk_to_numpy(graticule_data.GetLines().GetOffsetsArray())[:-1]
graticule_degrees = vtk_to_numpy(graticule_data.GetCellData().GetArray("degrees"))
graticule_is_parallel = vtk_to_numpy(graticule_data.GetCellData().GetArray("latitude"))
graticule_label_list = [
    (f"{degrees:g} {'N' if is_parallel else 'E'}", float(graticule_points[first_point][0]), float(graticule_points[first_point][1]))
    for first_point, degrees, is_parallel in zip(first_point_of_line, graticule_degrees, graticule_is_parallel)
]
graticule_labels = make_labels("graticule_labels", graticule_label_list, graticule_label_size)
show_graticule(view, graticule_height_above_fields)

paraview_scene.label_axes(view)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
paraview_scene.set_camera(view, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0], [-2500, -4800, 3200])
domain_bounds = bounds

currents_layout = CreateLayout("Currents")
currents_layout.SplitHorizontal(0, 0.5)
for cell, name in enumerate(current_names, start=1):
    current_view = CreateView("RenderView")
    AssignViewToLayout(view=current_view, layout=currents_layout, hint=cell)
    plane_display = Show(sources[name], current_view)
    plane_display.Representation = "Surface"
    ColorBy(plane_display, ("POINTS", name, "Magnitude"))
    plane_display.Ambient, plane_display.Diffuse = 1.0, 0.0
    arrows = add_plane_arrows(name, sources[name], name)
    arrows.ScaleArray = ["POINTS", name]
    arrows.VectorScaleMode = "Scale by Magnitude"
    arrows.ScaleFactor = arrow_spacing / largest_current[name]
    show_white(arrows, current_view).Translation = [0, 0, arrow_spacing]
    plane_height = sources[name].GetDataInformation().GetBounds()[4]
    show_stations(current_view, plane_height + arrow_spacing)
    box_display = show_white(sources["physical_domain_box"], current_view)
    box_display.LineWidth = 2
    plane_display.SetScalarBarVisibility(current_view, True)
    current_bar = paraview_scene.set_color_scale(current_view, name, "|K| (A/m)", [0.0, largest_current[name]], log_scale=False, bin_count=color_bin_count)
    current_bar.WindowLocation = "Lower Right Corner"
    add_title(current_view, f"{name}_title", name.replace("_", " "), domain_bounds)
    look_from_above(current_view, domain_bounds, scalar_bar_room)

green_view = CreateView("RenderView")
AssignViewToLayout(view=green_view, layout=CreateLayout("Green's functions"), hint=0)
panels = Threshold(registrationName="green_panels_B", Input=sources["green_panels"], Scalars=["POINTS", "panel"], LowerThreshold=0.5, UpperThreshold=1.5)
panels_display = Show(panels, green_view)
panels_display.Representation = "Surface"
ColorBy(panels_display, ("POINTS", "green_B", "Magnitude"))
panels_display.Ambient, panels_display.Diffuse = 1.0, 0.0
green_magnitude = array_magnitudes(sources["green_panels"], "green_B", [peak_time])
green_bar = paraview_scene.set_color_scale(green_view, "green_B", "|B| (nT/kA)", [0.0, green_magnitude.max()], log_scale=False, bin_count=color_bin_count)
green_bar.WindowLocation = "Lower Right Corner"
green_bar.ScalarBarLength = 0.4
panels_display.SetScalarBarVisibility(green_view, True)
coarse = add_plane_arrows("green_panels", sources["green_panels"], "green_B")
coarse_in_panels = Threshold(registrationName="green_panels_every_nth_node_inside", Input=coarse.Input, Scalars=["POINTS", "panel"], LowerThreshold=0.5, UpperThreshold=1.5)
coarse.Input = coarse_in_panels
coarse.ScaleFactor = arrow_spacing
show_white(coarse, green_view).Translation = [0, 0, arrow_spacing]
lines_display = show_white(sources["green_panels_lines"], green_view)
lines_display.LineWidth = 3
lines_display.Translation = [0, 0, arrow_spacing]

mosaic_bounds = sources["green_panels"].GetDataInformation().GetBounds()
panel_size = [(domain.grid.shape[axis] - 1) * domain.cell_size / 1e3 for axis in (0, 1)]
panel_offsets = [
    (mosaic_bounds[2 * axis + 1] - mosaic_bounds[2 * axis] - panel_size[axis]) / (count - 1)
    for axis, count in enumerate([main.spline_count_x, main.spline_count_y])
]
green_titles = []
for shape_index in range(shape_count):
    spline_x, spline_y = divmod(shape_index, main.spline_count_y)
    green_titles.append(
        (
            f"{shape_index:02d}: spline ({spline_x}, {spline_y})",
            float(mosaic_bounds[0] + spline_x * panel_offsets[0]),
            float(mosaic_bounds[2] + spline_y * panel_offsets[1] + panel_size[1] + title_size / 4),
        )
    )
show_white(make_labels("green_titles", green_titles, title_size), green_view)
look_from_above(green_view, mosaic_bounds, 2 * scalar_bar_room)

padding_view = CreateView("RenderView")
AssignViewToLayout(view=padding_view, layout=CreateLayout("Conductivity padding"), hint=0)
sigma_data = servermanager.Fetch(sources["sigma"])
first_x, last_x, first_y, last_y, first_z, _ = sigma_data.GetExtent()
spacing = sigma_data.GetSpacing()
surface_index = round(-sigma_data.GetOrigin()[2] / spacing[2])
ground = ExtractSubset(registrationName="sigma_ground", Input=sources["sigma"])
ground.VOI = [first_x, last_x, first_y, last_y, first_z, surface_index]
ground.UpdatePipeline()
ground_bounds = ground.GetDataInformation().GetBounds()

center_x, center_y = center_bounds[0], center_bounds[2]
cut = Clip(registrationName="sigma_ground_cut", Input=ground)
cut.ClipType = "Box"
cut.ClipType.UseReferenceBounds = 0
cut.ClipType.Position = [ground_bounds[0] - spacing[0], ground_bounds[2] - spacing[1], ground_bounds[4] - spacing[2]]
cut.ClipType.Length = [center_x - ground_bounds[0] + spacing[0], center_y - ground_bounds[2] + spacing[1], ground_bounds[5] - ground_bounds[4] + 2 * spacing[2]]
cut.Invert = 0
cut_display = Show(cut, padding_view)
ColorBy(cut_display, ("POINTS", "sigma", "X"))
cut_display.Ambient, cut_display.Diffuse = 1.0, 0.0

cut_surface = ExtractSurface(registrationName="sigma_ground_cut_surface", Input=cut)
pml_start = Contour(registrationName="pml_start", Input=cut_surface, ContourBy=["POINTS", "pml"], Isosurfaces=[0.5])
pml_start_display = Show(pml_start, padding_view)
ColorBy(pml_start_display, None)
pml_start_display.AmbientColor = pml_start_display.DiffuseColor = [0.0, 0.0, 0.0]
pml_start_display.LineWidth = 4

horizontal_sigma = vtk_to_numpy(sigma_data.GetPointData().GetArray("sigma"))[:, 0]
positive_sigma = horizontal_sigma[horizontal_sigma > 0]
sigma_range = [10 ** np.floor(np.log10(positive_sigma.min())), 10 ** np.ceil(np.log10(positive_sigma.max()))]  # whole decades around the data
cut_display.SetScalarBarVisibility(padding_view, True)
sigma_bar = paraview_scene.set_color_scale(padding_view, "sigma", "sigma, x and y edges (S/m)", sigma_range, log_scale=True, bin_count=10)
sigma_bar.ScalarBarLength = 0.4
sigma_bar.TitleFontSize = 16
sigma_bar.LabelFontSize = 14

box_displays = [Show(sources[name], padding_view) for name in ("physical_domain_box", "pml_outer_box")]
for box_display, color in zip(box_displays, ([1.0, 1.0, 1.0], [1.0, 1.0, 0.0])):
    ColorBy(box_display, None)
    box_display.AmbientColor = box_display.DiffuseColor = color
    box_display.LineWidth = 2

vertical_stretch = 4
for display in [cut_display, pml_start_display, *box_displays]:
    display.Scale = [1, 1, vertical_stretch]
padding_view.AxesGrid.DataScale = [1, 1, vertical_stretch]

legend = Text(
    registrationName="padding_legend",
    Text=f"black line, white box: physical domain\nyellow box: outer edge of the PML\ntop face (z = 0): mean of the top layer and the air\nvertical axis stretched {vertical_stretch} times",
)
legend_display = Show(legend, padding_view)
legend_display.WindowLocation = "Upper Left Corner"
legend_display.FontSize = 18

show_graticule(padding_view, 0)

paraview_scene.label_axes(padding_view)
paraview_scene.set_camera(padding_view, [center_x, center_y, 0], [-2500, -4800, 3200])

SetActiveView(view)
SaveState(os.path.join(folder, "fields.pvsm"))

# deleting the views releases their textures, otherwise VTK warns about leaked textures at exit
for each_view in list(GetViews()):
    Delete(each_view)
