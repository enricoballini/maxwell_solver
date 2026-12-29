import os
import sys

import matplotlib.image
import numpy as np
from paraview import servermanager
from paraview.simple import (
    AssignViewToLayout,
    Calculator,
    ColorBy,
    CreateLayout,
    CreateView,
    ExtractSubset,
    OpenDataFile,
    SaveScreenshot,
    Show,
    Slice,
    Text,
    Transform,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py:
#   pvbatch --force-offscreen-rendering paraview_figure.py
# writes results/figures/B_div_B_case_21_WRONG.png, the figure of the notes, at the measurement time where the reference current is largest.
# Columns: reference, reconstructed, difference. Upper row: |B| (nT) at z = -5 km seen from above, stations as white crosses.
# Lower row: |div B| (nT/km) on the cells of the ground, log scale with one decade per colour, vertical axis stretched. One colour scale per row.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
sys.path.insert(0, os.path.join(case_folder, "reference"))
import domain_reference  # noqa: E402

from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
figure_file = os.path.join(case_folder, "results", "figures", "B_div_B_case_21_WRONG.png")
image_size = [2400, 1300]  # pixels
image_margin = 6  # pixels of white kept around the figure
black, white = [0.0, 0.0, 0.0], [1.0, 1.0, 1.0]
div_b_vertical_stretch = 4  # the ground is 60 km thick and 600 km wide
div_b_decades = 9
b_bin_size = 25  # nT
columns = ["reference", "reconstructed", "difference"]


def point_values(source, array_name, time):
    source.UpdatePipeline(time)
    return vtk_to_numpy(servermanager.Fetch(source).GetPointData().GetArray(array_name))


def split_row(cell):
    """Splits a row of the layout in three panels and a narrow cell for the scalar bar, returns the four cells."""
    layout.SplitHorizontal(cell, 0.30)
    second = 2 * cell + 2
    layout.SplitHorizontal(second, 0.30 / 0.70)
    third = 2 * second + 2
    layout.SplitHorizontal(third, 0.75)
    return [2 * cell + 1, 2 * second + 1, 2 * third + 1, 2 * third + 2]


def create_white_view(cell):
    view = CreateView("RenderView")
    AssignViewToLayout(view=view, layout=layout, hint=cell)
    view.ViewTime = time
    view.UseColorPaletteForBackground = 0
    view.Background = white
    view.OrientationAxesVisibility = 0
    return view


def add_text(view, text, position, size, bold=0):
    display = Show(Text(Text=text), view)
    display.WindowLocation = "Any Location"
    display.Position = position
    display.FontSize = size
    display.Color = black
    display.Bold = bold


def show_flat(source, view, array_name):
    display = Show(source, view)
    display.Representation = "Surface"
    ColorBy(display, ("POINTS", array_name))
    display.Ambient, display.Diffuse, display.Specular = 1, 0, 0
    return display


def show_stations(view):
    """White crosses with a black outline. The outline is a second source: a source has one display per view."""
    for source, color, line_width, height in [(Transform(Input=stations), black, 11, 1), (stations, white, 5, 2)]:
        display = Show(source, view)
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = color
        display.Ambient, display.Diffuse = 1, 0
        display.LineWidth = line_width
        display.Translation = [0, 0, height]


def label_ticks(view, labels, font_sizes):
    axes = view.AxesGrid
    axes.Visibility = 1
    axes.AxesToLabel = 7  # only the lower sides
    axes.XTitle = axes.YTitle = axes.ZTitle = ""
    axes.GridColor = black
    for axis, axis_labels, font_size in zip("XYZ", labels, font_sizes):
        setattr(axes, f"{axis}AxisUseCustomLabels", 1)
        setattr(axes, f"{axis}AxisLabels", axis_labels)
        setattr(axes, f"{axis}LabelFontSize", font_size)
        setattr(axes, f"{axis}LabelColor", black)
    return axes


def add_scalar_bar(view, array_name, title, value_range, log_scale, bin_count, preset, labels, label_format):
    bar = paraview_scene.set_color_scale(view, array_name, "", value_range, log_scale=log_scale, bin_count=bin_count, preset=preset)
    bar.Visibility = 1
    bar.WindowLocation = "Any Location"
    bar.Position = [0.15, 0.17]
    bar.ScalarBarLength, bar.ScalarBarThickness = 0.66, 32
    bar.LabelColor, bar.LabelFontSize = black, 28
    bar.AutomaticLabelFormat, bar.LabelFormat = 0, label_format
    bar.AddRangeLabels = 0
    bar.UseCustomLabels, bar.CustomLabels = 1, labels
    add_text(view, title, [0.12, 0.87], 28)


current = OpenDataFile(f"{folder}/reference_current.pvd")
largest_current_per_time = [
    np.linalg.norm(point_values(current, "reference_current", t), axis=1).max() for t in current.TimestepValues
]
time = current.TimestepValues[int(np.argmax(largest_current_per_time))]
stations = OpenDataFile(f"{folder}/stations.vtp")
box = OpenDataFile(f"{folder}/physical_domain_box.vtp")
box.UpdatePipeline()
bounds = box.GetDataInformation().GetBounds()  # km
center_x, center_y = (bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2
x_nodes, y_nodes, _ = domain_reference.reference_grid.domain_nodes

planes, divergences, largest_b, largest_div_b = {}, {}, {}, {}
for name in columns:
    field = OpenDataFile(f"{folder}/{name}_B.pvd")
    field.UpdatePipeline(time)
    highest_node = field.GetDataInformation().GetExtent()[5]  # the reconstruction stops at the surface
    # the dual nodes inside the physical domain: the last one is half a cell before the box
    physical_part = ExtractSubset(Input=field, VOI=[x_nodes.start, x_nodes.stop - 1, y_nodes.start, y_nodes.stop - 1, 0, highest_node])
    plane = Slice(Input=physical_part)
    plane.SliceType.Origin = [center_x, center_y, -domain_reference.cell_size / 2e3]
    plane.SliceType.Normal = [0, 0, 1]
    array_name = "B_difference" if name == "difference" else "B"
    planes[name] = Calculator(Input=plane, ResultArrayName="magnitude_B", Function=f"mag({array_name})")
    largest_b[name] = point_values(planes[name], "magnitude_B", time).max()
    divergences[name] = OpenDataFile(f"{folder}/{name}_div_B.pvd")
    largest_div_b[name] = point_values(divergences[name], "abs_div_B", time).max()
    print(f"t = {time:.2f} s, {name}: highest |B| {largest_b[name]:.4g} nT, highest |div B| {largest_div_b[name]:.4g} nT/km")

layout = CreateLayout("Figure")
layout.SplitVertical(0, 0.5)
upper_cells, lower_cells = split_row(1), split_row(2)
for name, upper_cell, lower_cell in zip(columns, upper_cells, lower_cells):
    map_view = create_white_view(upper_cell)
    show_flat(planes[name], map_view, "magnitude_B")
    show_stations(map_view)
    label_ticks(map_view, [[0, 200, 400, 600], [0, 200, 400, 600], []], [58, 58, 58])
    add_text(map_view, name, [0.36, 0.93], 34, bold=1)
    add_text(map_view, "x (km)", [0.47, 0.01], 26)
    add_text(map_view, "y (km)", [0.0, 0.93], 26)
    focal_point = [center_x - 15, center_y - 10]  # room for the labels
    map_view.CameraParallelProjection = 1
    map_view.CameraFocalPoint = [*focal_point, 0]
    map_view.CameraPosition = [*focal_point, 10_000]
    map_view.CameraViewUp = [0, 1, 0]
    map_view.CameraParallelScale = 400

    ground_view = create_white_view(lower_cell)
    show_flat(divergences[name], ground_view, "abs_div_B").Scale = [1, 1, div_b_vertical_stretch]
    axes = label_ticks(ground_view, [[200, 400], [200, 400], [-50, -30, -10]], [28, 52, 28])
    axes.DataScale = [1, 1, div_b_vertical_stretch]
    add_text(ground_view, "x (km)", [0.74, 0.13], 26)
    add_text(ground_view, "y (km)", [0.08, 0.17], 26)
    add_text(ground_view, "z (km)", [0.0, 0.86], 26)
    paraview_scene.set_camera(ground_view, [center_x, center_y, -110], [-2500, -4800, 3200])
    ground_view.CameraParallelProjection = 1
    ground_view.CameraParallelScale = 455

# the colour scales are shared: set them after the ColorBy of all the views (ColorBy rescales them)
top_b = np.ceil(max(largest_b.values()) / (2 * b_bin_size)) * 2 * b_bin_size
add_scalar_bar(
    create_white_view(upper_cells[3]), "magnitude_B", "B (nT)", [0, top_b], False, round(top_b / b_bin_size), "Viridis",
    np.arange(0, top_b + 1, 2 * b_bin_size).tolist(), "{:.0f}",
)  # fmt: skip
top_decade = int(np.ceil(np.log10(max(largest_div_b.values()))))
decades = [10.0**k for k in range(top_decade - div_b_decades, top_decade + 1)]
add_scalar_bar(
    create_white_view(lower_cells[3]), "abs_div_B", "div B (nT/km)", [decades[0], decades[-1]], True, div_b_decades, "Inferno",
    decades, "{:.0e}",
)  # fmt: skip

os.makedirs(os.path.dirname(figure_file), exist_ok=True)
SaveScreenshot(figure_file, layout, ImageResolution=image_size, SeparatorWidth=0, FontScaling="Do not scale fonts")
image = matplotlib.image.imread(figure_file)[..., :3]
rows, pixel_columns = np.nonzero((image < 1).any(axis=2))
trimmed = image[rows.min() : rows.max() + 1, pixel_columns.min() : pixel_columns.max() + 1]
margin = [(image_margin, image_margin)] * 2 + [(0, 0)]
matplotlib.image.imsave(figure_file, np.pad(trimmed, margin, constant_values=1))
print(figure_file)
