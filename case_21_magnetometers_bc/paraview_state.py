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
    ProgrammableSource,
    SaveState,
    SetActiveView,
    Show,
    Slice,
    Text,
    a3DText,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source; the state opens at the measurement time where the reference current is largest. Colour scales: viridis in 10 bins. Coordinates in km, z = 0 at the ground.
# Tab "Reference fields": E and B of the reference run (outline of the volume, white arrows giving the direction, horizontal slice on the first node plane with z >= 0:
# E at z = 0, B at z = 5 km, log scale; the range of the scale is the 1st to the 99th percentile in the physical domain, the PML is above it), the reference sheet current (arrows on z = z0, length and colour |K|), the stations (white crosses),
# the center of the map projection, parallels and meridians. Loaded but hidden: the fields of the reconstruction and their difference from the reference, the boundary data, the grids.
# Tab "Source current": the reference sheet current seen from above, |K| on z = z0 with the arrows (length proportional to |K|, black), stations as white crosses, the physical domain as a white box.
# Tab "Boundary data": B_x, B_y on the plane k_g + 1/2 (z = 5 km) seen from above, the reference (left) and the interpolation of the station values (right), the boundary data of the
# reconstruction; each with its own linear colour scale and arrow length, white arrows along B, stations as white crosses.
# Tabs "Comparison E" (|E| at z = -10 km) and "Comparison B" (|B| at z = -5 km), one cell below the surface, in the ground: the physical domain seen from above, reference (left),
# reconstructed (middle), the difference of the two (right). Each with its own linear colour scale.
# Second row of "Comparison B": |div B| (nT/km) on the cells of the ground in the physical domain, below the panel of the same field: reference, reconstructed, and div of the
# difference. One black-red-yellow log scale for the three (one decade per colour, the highest decade holds the largest value), vertical axis stretched. The Yee update keeps div B at round-off.
# Tab "Conductivity padding": the ground with the PML, from the bottom of the grid up to the surface plane (z = 0), the south-west quarter (x and y below the projection center)
# cut away to show the inside, coloured by sigma (x and y edges, log scale in 10 bins, vertical axis stretched). The x and y edges on the surface plane have the mean of the top layer and the air.
# The black lines mark where the PML starts, the padding is what lies outside them. The air (sigma = 0) is not drawn.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
sys.path.insert(0, os.path.dirname(case_folder))
sys.path.insert(0, os.path.join(case_folder, "reference"))
import domain_reference  # noqa: E402
import main_reference  # noqa: E402

from utils import paraview_scene  # noqa: E402

graticule_height_above_fields = 10  # km, above the E slice (z = 0) and the B slice (z = 5 km)
graticule_label_size = 18  # km
color_bin_count = 10
title_size = 40  # km, height of the titles of the views seen from above
scalar_bar_room = 250  # km, free space on the right of a view with a scalar bar
current_arrow_stride = 5  # nodes between two arrows of a current or of a Green's function
div_b_vertical_stretch = 4  # the ground is 60 km thick and 600 km wide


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
    panel_aspect_ratio: float = 1.0,
) -> None:
    """Parallel projection from the top, x to the right and y upwards, fitted to the horizontal bounds and the title.

    room_on_the_right (km): space left free for a scalar bar. panel_aspect_ratio: width over height of the view, the map is fitted to the narrower side.
    """
    center = [(bounds[0] + bounds[1] + room_on_the_right) / 2, (bounds[2] + bounds[3] + 2 * title_size) / 2]
    height_scale = 0.7 * (bounds[3] - bounds[2] + 2 * title_size)
    width_scale = 0.55 * (bounds[1] - bounds[0] + room_on_the_right) / panel_aspect_ratio
    target_view.InteractionMode = "2D"
    target_view.CameraParallelProjection = 1
    target_view.CameraFocalPoint = [*center, 0]
    target_view.CameraPosition = [*center, 10_000]
    target_view.CameraViewUp = [0, 1, 0]
    target_view.CameraParallelScale = np.maximum(height_scale, width_scale)
    target_view.OrientationAxesVisibility = 0


folder = os.path.join(case_folder, "results", "paraview")
file_names = {
    "reference_E": "reference_E.pvd",
    "reference_B": "reference_B.pvd",
    "reference_current": "reference_current.pvd",
    "reconstructed_E": "reconstructed_E.pvd",
    "reconstructed_B": "reconstructed_B.pvd",
    "difference_E": "difference_E.pvd",
    "difference_B": "difference_B.pvd",
    "reference_div_B": "reference_div_B.pvd",
    "reconstructed_div_B": "reconstructed_div_B.pvd",
    "difference_div_B": "difference_div_B.pvd",
    "reference_boundary": "reference_boundary.pvd",
    "reconstructed_boundary": "reconstructed_boundary.pvd",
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
    hidden_names=[name for name in file_names if name.startswith(("reconstructed_", "difference_", "reference_boundary"))] + ["primal_grid", "dual_grid", "reference_current", "stations", "reference_div_B"],
)
measurement_times = list(sources["reference_B"].TimestepValues)
largest_current_per_time = []
for time in measurement_times:
    sources["reference_current"].UpdatePipeline(time)
    current = vtk_to_numpy(servermanager.Fetch(sources["reference_current"]).GetPointData().GetArray("reference_current"))
    largest_current_per_time.append(np.linalg.norm(current, axis=1).max())
peak_time = measurement_times[int(np.argmax(largest_current_per_time))]
GetAnimationScene().AnimationTime = peak_time

field_ranges = {}
for field, unit in [("E", "V/km"), ("B", "nT")]:
    source = sources[f"reference_{field}"]
    source.UpdatePipeline(peak_time)
    data = servermanager.Fetch(source)
    bounds = data.GetBounds()
    first_node_in_air = data.GetOrigin()[2] + np.ceil(-data.GetOrigin()[2] / data.GetSpacing()[2]) * data.GetSpacing()[2]
    dimensions = data.GetDimensions()
    values = vtk_to_numpy(data.GetPointData().GetArray(field)).reshape(dimensions[2], dimensions[1], dimensions[0], 3)
    plane_index = round((first_node_in_air - data.GetOrigin()[2]) / data.GetSpacing()[2])
    x_nodes, y_nodes, _ = domain_reference.reference_grid.domain_nodes
    physical_plane = values[plane_index, y_nodes, x_nodes]
    magnitude = np.linalg.norm(physical_plane, axis=-1).ravel()
    paraview_scene.show_slice(view, source, field, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, first_node_in_air], [0, 0, 1])
    field_ranges[field] = np.percentile(magnitude[magnitude > 0], [1, 99])
    paraview_scene.set_color_scale(view, field, f"|{field}| ({unit})", field_ranges[field], log_scale=True, bin_count=color_bin_count)
    paraview_scene.add_arrows(view, source, field, "No scale array", scale_factor=15, maximum_sample_count=1000)


def array_magnitudes(source: Any, array_name: str, times: list[float]) -> np.ndarray:
    """|array_name| of source at all its points and the given times, one array."""
    magnitudes = []
    for time in times:
        source.UpdatePipeline(time)
        values = vtk_to_numpy(servermanager.Fetch(source).GetPointData().GetArray(array_name))
        magnitudes.append(np.linalg.norm(values, axis=1))
    return np.concatenate(magnitudes)


largest_current = {"reference_current": array_magnitudes(sources["reference_current"], "reference_current", [peak_time]).max()}
arrow_spacing = current_arrow_stride * domain_reference.cell_size / 1e3  # km

reference_arrows = add_plane_arrows("reference_current", sources["reference_current"], "reference_current")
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
    Text=f"{main_reference.projection_center_latitude} N, {main_reference.projection_center_longitude} E",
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

current_view = CreateView("RenderView")
AssignViewToLayout(view=current_view, layout=CreateLayout("Source current"), hint=0)
sheet_display = Show(sources["reference_current"], current_view)
sheet_display.Representation = "Surface"
ColorBy(sheet_display, ("POINTS", "reference_current", "Magnitude"))
sheet_display.Ambient, sheet_display.Diffuse = 1.0, 0.0
sheet_display.SetScalarBarVisibility(current_view, True)
current_bar = paraview_scene.set_color_scale(current_view, "reference_current", "|K| reference (A/m)", [0.0, largest_current["reference_current"]], log_scale=False, bin_count=color_bin_count)
current_bar.WindowLocation = "Lower Right Corner"
sheet_height = sources["reference_current"].GetDataInformation().GetBounds()[4]
current_arrows_display = Show(reference_arrows, current_view)
current_arrows_display.ColorArrayName = ["POINTS", ""]
current_arrows_display.AmbientColor = current_arrows_display.DiffuseColor = [0.0, 0.0, 0.0]
current_arrows_display.Translation = [0, 0, arrow_spacing]
show_stations(current_view, sheet_height + arrow_spacing)
box_bottom = sources["physical_domain_box"].GetDataInformation().GetBounds()[4]
show_white(sources["physical_domain_box"], current_view).Translation = [0, 0, sheet_height + arrow_spacing - box_bottom]  # above the sheet, seen from above
add_title(current_view, "reference_current_title", "reference current", domain_bounds)
look_from_above(current_view, domain_bounds, scalar_bar_room, panel_aspect_ratio=1.5)

boundary_names = ["reference_boundary", "reconstructed_boundary"]
largest_boundary = {name: array_magnitudes(sources[name], name, [peak_time]).max() for name in boundary_names}
boundary_layout = CreateLayout("Boundary data")
boundary_layout.SplitHorizontal(0, 0.5)
for cell, name in enumerate(boundary_names, start=1):
    boundary_view = CreateView("RenderView")
    AssignViewToLayout(view=boundary_view, layout=boundary_layout, hint=cell)
    plane_display = Show(sources[name], boundary_view)
    plane_display.Representation = "Surface"
    ColorBy(plane_display, ("POINTS", name, "Magnitude"))
    plane_display.Ambient, plane_display.Diffuse = 1.0, 0.0
    arrows = add_plane_arrows(name, sources[name], name)
    show_white(arrows, boundary_view).Translation = [0, 0, arrow_spacing]
    arrows.ScaleFactor = arrow_spacing / largest_boundary[name]
    arrows.ScaleArray = ["POINTS", name]
    arrows.VectorScaleMode = "Scale by Magnitude"
    plane_height = sources[name].GetDataInformation().GetBounds()[4]
    show_stations(boundary_view, plane_height + arrow_spacing)
    show_white(sources["physical_domain_box"], boundary_view).LineWidth = 2
    plane_display.SetScalarBarVisibility(boundary_view, True)
    boundary_bar = paraview_scene.set_color_scale(boundary_view, name, "|B_t| (nT)", [0.0, largest_boundary[name]], log_scale=False, bin_count=color_bin_count)
    boundary_bar.WindowLocation = "Lower Right Corner"
    add_title(boundary_view, f"{name}_title", name.replace("_", " "), domain_bounds)
    look_from_above(boundary_view, domain_bounds, scalar_bar_room)

physical_bounds = sources["physical_domain_box"].GetDataInformation().GetBounds()
x_nodes, y_nodes, _ = domain_reference.reference_grid.domain_nodes
physical_extent = [x_nodes.start, x_nodes.stop, y_nodes.start, y_nodes.stop]  # nodes along x and y
comparison_layouts = {}
for field, unit, layout_name, slice_height in [("E", "V/km", "Comparison E", -domain_reference.cell_size / 1e3), ("B", "nT", "Comparison B", -domain_reference.cell_size / 2e3)]:
    comparison_layout = CreateLayout(layout_name)
    comparison_layouts[field] = comparison_layout
    if field == "B":  # |B| in the upper row, div B in the lower one
        comparison_layout.SplitVertical(0, 0.5)
        comparison_layout.SplitHorizontal(1, 1 / 3)
        comparison_layout.SplitHorizontal(4, 0.5)
        comparison_layout.SplitHorizontal(2, 1 / 3)
        comparison_layout.SplitHorizontal(6, 0.5)
        cells, panel_aspect_ratio = [3, 9, 10], 1.2
    else:
        comparison_layout.SplitHorizontal(0, 1 / 3)
        comparison_layout.SplitHorizontal(2, 0.5)
        cells, panel_aspect_ratio = [1, 5, 6], 0.6
    columns = [(f"reference_{field}", field, "reference"), (f"reconstructed_{field}", field, "reconstructed"), (f"difference_{field}", f"{field}_difference", "difference")]
    slices = []
    for source_name, array_name, title in columns:
        sources[source_name].UpdatePipeline(peak_time)
        highest_node = sources[source_name].GetDataInformation().GetExtent()[5]  # the reconstruction stops at the surface
        physical_part = ExtractSubset(registrationName=f"{source_name}_physical_domain", Input=sources[source_name])
        physical_part.VOI = [*physical_extent, 0, highest_node]
        plane = Slice(registrationName=f"{source_name}_horizontal_slice", Input=physical_part)
        plane.SliceType.Origin = [(physical_bounds[0] + physical_bounds[1]) / 2, (physical_bounds[2] + physical_bounds[3]) / 2, slice_height]
        plane.SliceType.Normal = [0, 0, 1]
        plane.UpdatePipeline(peak_time)
        slices.append((plane, array_name, title))
    for cell, (plane, array_name, title) in zip(cells, slices):
        largest = np.linalg.norm(vtk_to_numpy(servermanager.Fetch(plane).GetPointData().GetArray(array_name)), axis=1).max()
        comparison_view = CreateView("RenderView")
        AssignViewToLayout(view=comparison_view, layout=comparison_layout, hint=cell)
        plane_display = Show(plane, comparison_view)
        ColorBy(plane_display, ("POINTS", array_name, "Magnitude"))
        plane_display.Ambient, plane_display.Diffuse = 1.0, 0.0
        color_map_name = f"{field}_{title}_ground"
        bar = paraview_scene.set_color_scale(comparison_view, color_map_name, f"|{array_name.replace('_', ' ')}| ({unit})", [0.0, largest], log_scale=False, bin_count=color_bin_count)
        plane_display.LookupTable = GetColorTransferFunction(color_map_name)
        plane_display.SetScalarBarVisibility(comparison_view, True)
        bar.WindowLocation = "Lower Right Corner"
        bar.ScalarBarLength = 0.4
        show_stations(comparison_view, 1)
        show_white(sources["physical_domain_box"], comparison_view).LineWidth = 2
        add_title(comparison_view, f"{field}_{title}_title", f"{field}, {title}", physical_bounds)
        look_from_above(comparison_view, physical_bounds, scalar_bar_room, panel_aspect_ratio=panel_aspect_ratio)

div_b_names = ["reference_div_B", "reconstructed_div_B", "difference_div_B"]
div_b_values = {}
for name in div_b_names:
    sources[name].UpdatePipeline(peak_time)
    div_b_values[name] = vtk_to_numpy(servermanager.Fetch(sources[name]).GetPointData().GetArray("abs_div_B"))
top_div_b_decade = np.ceil(np.log10(np.max([values.max() for values in div_b_values.values()])))
div_b_range = [10 ** (top_div_b_decade - color_bin_count), 10 ** top_div_b_decade]  # one decade per colour
div_b_views = []
for cell, name in zip([5, 13, 14], div_b_names):
    div_b_view = CreateView("RenderView")
    AssignViewToLayout(view=div_b_view, layout=comparison_layouts["B"], hint=cell)
    div_b_display = Show(sources[name], div_b_view)
    div_b_display.Representation = "Surface"
    ColorBy(div_b_display, ("POINTS", "abs_div_B"))
    div_b_display.Ambient, div_b_display.Diffuse = 1.0, 0.0
    div_b_display.Scale = [1, 1, div_b_vertical_stretch]
    div_b_view.AxesGrid.DataScale = [1, 1, div_b_vertical_stretch]
    div_b_title = Text(registrationName=f"{name}_title", Text=f"{name.replace('_div_B', '')}, z stretched {div_b_vertical_stretch} times")
    div_b_title_display = Show(div_b_title, div_b_view)
    div_b_title_display.WindowLocation = "Upper Left Corner"
    div_b_title_display.FontSize = 14
    paraview_scene.label_axes(div_b_view)
    div_b_views.append(div_b_view)
# the colour map is shared: set it once, after the ColorBy of all the views (ColorBy rescales it); its bar in the right view
div_b_display.SetScalarBarVisibility(div_b_view, True)
div_b_bar = paraview_scene.set_color_scale(div_b_view, "abs_div_B", "|div B| (nT/km)", div_b_range, log_scale=True, bin_count=color_bin_count, preset="Black-Body Radiation")
div_b_bar.ScalarBarLength = 0.4
div_b_bar.WindowLocation = "Lower Right Corner"
div_b_bar.TitleFontSize = 16
div_b_bar.LabelFontSize = 14
div_b_bounds = sources["reconstructed_div_B"].GetDataInformation().GetBounds()
for div_b_view in div_b_views:
    paraview_scene.set_camera(div_b_view, [(div_b_bounds[0] + div_b_bounds[1]) / 2, (div_b_bounds[2] + div_b_bounds[3]) / 2, 0], [-2500, -4800, 3200])
    focal_point = np.array(div_b_view.CameraFocalPoint)
    div_b_view.CameraPosition = list(focal_point + 1.4 * (np.array(div_b_view.CameraPosition) - focal_point))  # room for the scalar bar

padding_view = CreateView("RenderView")
AssignViewToLayout(view=padding_view, layout=CreateLayout("Conductivity padding"), hint=0)
sigma_data = servermanager.Fetch(sources["sigma"])
first_x, last_x, first_y, last_y, first_z, _ = sigma_data.GetExtent()
spacing = sigma_data.GetSpacing()
ground_surface_z_index = round(-sigma_data.GetOrigin()[2] / spacing[2])
ground = ExtractSubset(registrationName="sigma_ground", Input=sources["sigma"])
ground.VOI = [first_x, last_x, first_y, last_y, first_z, ground_surface_z_index]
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
