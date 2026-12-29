import os
import sys

from paraview.simple import (
    AssignViewToLayout,
    ColorBy,
    CreateLayout,
    CreateView,
    ExtractSubset,
    OpenDataFile,
    SaveScreenshot,
    Show,
    Slice,
    Text,
)

# Run with ParaView's pvbatch after postprocess.py:
#   pvbatch --force-offscreen-rendering paraview_figure.py
# writes results/figures/non_uniqueness_E_from_B.png, the figure of the notes: |E| (log scale) and |B| of run 1 (left) and run 2 (right)
# on the slice across x through the middle of the domain, at the snapshot with t - t_1 nearest to the relaxation time.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
sys.path.insert(0, os.path.dirname(case_folder))
import domain  # noqa: E402
import main  # noqa: E402

from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
figure_file = os.path.join(case_folder, "results", "figures", "non_uniqueness_E_from_B.png")
image_size = [1800, 1240]  # pixels
black = [0.0, 0.0, 0.0]
field_scales = {
    # field: (unit, value range, log scale, labels of the scalar bar, their format), the same for the two runs
    "E": ("V/km", [1e-1, 1e7], True, [10.0**k for k in range(-1, 8, 2)], "{:.0e}"),
    "B": ("nT", [0, 8], False, [0, 2, 4, 6, 8], "{:.0f}"),
}

box = OpenDataFile(f"{folder}/domain_box.vtp")
box.UpdatePipeline()
bounds = box.GetDataInformation().GetBounds()  # km
center = [(bounds[2 * axis] + bounds[2 * axis + 1]) / 2 for axis in range(3)]


def add_text(view, text, position, size, bold=0):
    display = Show(Text(Text=text), view)
    display.WindowLocation = "Any Location"
    display.Position = position
    display.FontSize = size
    display.Color = black
    display.Bold = bold


def slice_of_domain(source, is_dual):
    """Slice across x through the middle of the domain, without the PML."""
    first_node = domain.node_index(domain.pml_width)
    voi = []
    for node_count in domain.grid_shape:
        last_node = node_count - 1 - first_node
        voi += [first_node, last_node - 1 if is_dual else last_node]
    plane = Slice(Input=ExtractSubset(Input=source, VOI=voi))
    plane.SliceType.Origin = center
    plane.SliceType.Normal = [1, 0, 0]
    return plane


layout = CreateLayout("Figure")
layout.SplitVertical(0, 0.5)
layout.SplitHorizontal(1, 0.5)
layout.SplitHorizontal(2, 0.5)

for name, cell in zip(("E1", "E2", "B1", "B2"), (3, 4, 5, 6)):
    field, run = name
    unit, value_range, log_scale, bar_labels, bar_format = field_scales[field]
    source = OpenDataFile(f"{folder}/{name}.pvd")
    time = min(source.TimestepValues, key=lambda t: abs(t - main.relaxation_time * 1e6))  # us
    plane = slice_of_domain(source, is_dual=field == "B")
    plane.UpdatePipeline(time)
    print(f"{name}, t - t_1 = {time:.1f} us: highest value {plane.PointData[name].GetRange(-1)[1]:.4g} {unit}")

    view = CreateView("RenderView")
    AssignViewToLayout(view=view, layout=layout, hint=cell)
    view.ViewTime = time
    view.UseColorPaletteForBackground = 0
    view.Background = [1.0, 1.0, 1.0]
    view.OrientationAxesVisibility = 0

    display = Show(plane, view)
    ColorBy(display, ("POINTS", name, "Magnitude"))
    display.SetScalarBarVisibility(view, True)
    display.Ambient, display.Diffuse, display.Specular = 1, 0, 0
    bar = paraview_scene.set_color_scale(view, name, "", value_range, log_scale=log_scale, bin_count=8)
    bar.WindowLocation = "Any Location"
    bar.Position = [0.75, 0.20]
    bar.ScalarBarLength, bar.ScalarBarThickness = 0.66, 30
    bar.LabelColor, bar.LabelFontSize = black, 28
    bar.AutomaticLabelFormat, bar.LabelFormat = 0, bar_format
    bar.AddRangeLabels = 0
    bar.UseCustomLabels, bar.CustomLabels = 1, bar_labels

    add_text(view, rf"$\mathbf{{{field}}}_{run}$", [0.38, 0.91], 36, bold=1)
    add_text(view, unit, [0.75, 0.88], 27)
    add_text(view, "y (km)", [0.39, 0.01], 27)
    add_text(view, "z (km)", [0.03, 0.91], 27)

    axes = view.AxesGrid
    axes.Visibility = 1
    axes.AxesToLabel = 7  # only the lower sides
    axes.XTitle = axes.YTitle = axes.ZTitle = ""
    axes.XAxisUseCustomLabels, axes.XAxisLabels = 1, []
    axes.YAxisUseCustomLabels, axes.YAxisLabels = 1, [20, 40, 60, 80]
    axes.ZAxisUseCustomLabels, axes.ZAxisLabels = 1, [-20, 0, 20, 40, 60]
    axes.YLabelFontSize = axes.ZLabelFontSize = 84
    axes.YLabelColor = axes.ZLabelColor = axes.GridColor = black

    # seen along x, y to the right and z upwards; shifted to leave room for the scalar bar and the labels
    focal_point = [center[0], center[1] + 13, center[2] - 6]
    view.CameraParallelProjection = 1
    view.CameraFocalPoint = focal_point
    view.CameraPosition = [600, *focal_point[1:]]
    view.CameraViewUp = [0, 0, 1]
    view.CameraParallelScale = 69

os.makedirs(os.path.dirname(figure_file), exist_ok=True)
SaveScreenshot(figure_file, layout, ImageResolution=image_size, SeparatorWidth=0, FontScaling="Do not scale fonts")
print(figure_file)
