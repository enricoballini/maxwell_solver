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
    ExtractSubset,
    ExtractSurface,
    GetAnimationScene,
    GetColorTransferFunction,
    GetDisplayProperties,
    GetScalarBar,
    GetViews,
    Glyph,
    Hide,
    OpenDataFile,
    ProgrammableSource,
    Render,
    SaveState,
    SetActiveView,
    Slice,
    Show,
    Text,
    a3DText,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source, at the last time step. E and B: outline of the volume, white arrows (direction only,
# fixed length) at about 1000 points spread in the volume, and a horizontal slice on the first node plane with z >= 0 (E at z = 0, B at z = 5 km), log colour scale from 1% to 99% of the nonzero values.
# Axes with ticks in km (z = 0 at the ground).
# The grids are loaded but hidden.
# The center of the map projection (main.py): white vertical line from the ground, labelled with its latitude and longitude.
# Parallels and meridians (white lines, labelled at their first end), projected like the ground conductivity, on both tabs.
# Second tab "Conductivity padding": the ground with the PML, from the bottom of the grid up to the surface plane (z = 0), the south-west quarter (x and y below the projection center)
# cut away to show the inside, coloured by sigma (x and y edges, log scale in 10 bins, vertical axis stretched). The x and y edges on the surface plane have the mean of the top layer and the air.
# The black lines mark where the PML starts, the padding is what lies outside them. The air (sigma = 0) is not drawn.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
import main  # noqa: E402

graticule_height_above_fields = 10  # km, above the E slice (z = 0) and the B slice (z = 5 km)
graticule_label_size = 60  # km


def label_axes(view):
    view.AxesGrid.Visibility = 1
    view.AxesGrid.XTitle, view.AxesGrid.YTitle, view.AxesGrid.ZTitle = "x (km)", "y (km)", "z (km)"
    for axis in "XYZ":
        setattr(view.AxesGrid, f"{axis}TitleFontSize", 16)
        setattr(view.AxesGrid, f"{axis}LabelFontSize", 14)


def show_graticule(target_view, height):
    """Parallels and meridians with their labels in target_view, lifted by height (km) from the ground."""
    for source in (sources["graticule"], graticule_labels):
        display = Show(source, target_view)
        display.ColorArrayName = ["POINTS", ""]
        display.AmbientColor = display.DiffuseColor = [1.0, 1.0, 1.0]
        display.LineWidth = 2
        display.Translation = [0, 0, height]
    label_display = GetDisplayProperties(graticule_labels, target_view)
    label_display.Ambient, label_display.Diffuse = 1.0, 0.0


folder = os.path.join(case_folder, "results", "paraview")
view = CreateView("RenderView")
AssignViewToLayout(view=view, layout=CreateLayout("Layout #1"), hint=0)
sources = {
    name: OpenDataFile(os.path.join(folder, file_name), registrationName=name)
    for name, file_name in [
        ("E", "E.pvd"),
        ("B", "B.pvd"),
        ("line_current", "line_current.pvd"),
        ("sigma", "sigma.vti"),
        ("primal_grid", "primal_grid.vtp"),
        ("dual_grid", "dual_grid.vtp"),
        ("physical_domain_box", "physical_domain_box.vtp"),
        ("pml_outer_box", "pml_outer_box.vtp"),
        ("projection_center", "projection_center.vtp"),
        ("graticule", "graticule.vtp"),
    ]
}
scene = GetAnimationScene()
scene.UpdateAnimationUsingDataTimeSteps()
scene.PlayMode = "Snap To TimeSteps"
last_time = scene.TimeKeeper.TimestepValues[-1]
scene.AnimationTime = last_time
displays = {name: Show(source, view) for name, source in sources.items()}
for name in ["primal_grid", "dual_grid"]:
    Hide(sources[name], view)

for name, unit in [("E", "V/km"), ("B", "nT")]:
    sources[name].UpdatePipeline(last_time)
    data = servermanager.Fetch(sources[name])
    magnitude = np.linalg.norm(vtk_to_numpy(data.GetPointData().GetArray(name)), axis=1)
    bounds = data.GetBounds()
    plane = Slice(registrationName=f"{name}_slice", Input=sources[name])
    first_node_in_air = data.GetOrigin()[2] + np.ceil(-data.GetOrigin()[2] / data.GetSpacing()[2]) * data.GetSpacing()[2]
    plane.SliceType.Origin = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, first_node_in_air]
    plane.SliceType.Normal = [0, 0, 1]
    plane_display = Show(plane, view)
    ColorBy(plane_display, ("POINTS", name, "Magnitude"))
    plane_display.SetScalarBarVisibility(view, True)
    color_map = GetColorTransferFunction(name)
    color_map.ApplyPreset("Viridis", True)
    color_map.AutomaticRescaleRangeMode = "Never"
    color_map.RescaleTransferFunction(*np.percentile(magnitude[magnitude > 0], [1, 99]))
    color_map.MapControlPointsToLogSpace()
    color_map.UseLogScale = 1
    GetScalarBar(color_map, view).Title = f"|{name}| ({unit})"
    GetScalarBar(color_map, view).ComponentTitle = ""
    arrows = Glyph(registrationName=f"{name}_arrows", Input=sources[name], GlyphType="Arrow")
    arrows.OrientationArray = ["POINTS", name]
    arrows.ScaleArray = ["POINTS", "No scale array"]
    arrows.GlyphMode = "Uniform Spatial Distribution (Bounds Based)"
    arrows.MaximumNumberOfSamplePoints = 1000
    arrows.ScaleFactor = 40
    arrows_display = Show(arrows, view)
    arrows_display.ColorArrayName = ["POINTS", ""]
    arrows_display.AmbientColor = arrows_display.DiffuseColor = [1.0, 1.0, 1.0]

current_map = GetColorTransferFunction("current")
current_map.ApplyPreset("Viridis", True)
GetColorTransferFunction("pml").ApplyPreset("Viridis", True)
current_map.AutomaticRescaleRangeMode = "Never"
current_map.RescaleTransferFunction(0.0, float(np.load(os.path.join(case_folder, "results", "source.npz"))["g"].max()))
displays["line_current"].LineWidth = 3
displays["line_current"].SetScalarBarVisibility(view, True)
GetScalarBar(current_map, view).Title = "current (A)"

displays["projection_center"].LineWidth = 4
displays["projection_center"].AmbientColor = displays["projection_center"].DiffuseColor = [1.0, 1.0, 1.0]
center_bounds = sources["projection_center"].GetDataInformation().GetBounds()
label = a3DText(
    registrationName="projection_center_label",
    Text=f"{main.projection_center_latitude} N, {main.projection_center_longitude} E",
)
label_display = Show(label, view)
label_display.Scale = [80, 80, 80]
label_display.AmbientColor = label_display.DiffuseColor = [1.0, 1.0, 1.0]
label_display.Ambient, label_display.Diffuse = 1.0, 0.0
label_display.Orientation = [90, 0, 0]
label_display.Translation = [center_bounds[0], center_bounds[2], center_bounds[5] + 40]

graticule_data = servermanager.Fetch(sources["graticule"])
graticule_points = vtk_to_numpy(graticule_data.GetPoints().GetData())
first_point_of_line = vtk_to_numpy(graticule_data.GetLines().GetOffsetsArray())[:-1]
graticule_degrees = vtk_to_numpy(graticule_data.GetCellData().GetArray("degrees"))
graticule_is_parallel = vtk_to_numpy(graticule_data.GetCellData().GetArray("latitude"))
graticule_label_list = [
    (f"{degrees:g} {'N' if is_parallel else 'E'}", float(graticule_points[first_point][0]), float(graticule_points[first_point][1]))
    for first_point, degrees, is_parallel in zip(first_point_of_line, graticule_degrees, graticule_is_parallel)
]
# one source for all the labels: every text source shown in a view is one more actor, and with 12 or more the offscreen renderer of pvbatch runs out of textures
graticule_labels = ProgrammableSource(registrationName="graticule_labels")
graticule_labels.OutputDataSetType = "vtkPolyData"
graticule_labels.Script = f"""
from vtkmodules.vtkCommonTransforms import vtkTransform
from vtkmodules.vtkFiltersCore import vtkAppendPolyData
from vtkmodules.vtkFiltersGeneral import vtkTransformFilter
from vtkmodules.vtkRenderingFreeType import vtkVectorText

all_labels = vtkAppendPolyData()
for label_text, x, y in {graticule_label_list!r}:
    vector_text = vtkVectorText()
    vector_text.SetText(label_text)
    placement = vtkTransform()
    placement.Translate(x, y, 0)
    placement.Scale({graticule_label_size}, {graticule_label_size}, {graticule_label_size})
    placed_label = vtkTransformFilter()
    placed_label.SetInputConnection(vector_text.GetOutputPort())
    placed_label.SetTransform(placement)
    placed_label.Update()
    all_labels.AddInputData(placed_label.GetOutput())
all_labels.Update()
output.ShallowCopy(all_labels.GetOutput())
"""
show_graticule(view, graticule_height_above_fields)

label_axes(view)
Render(view)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
view.CameraFocalPoint = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0]
view.CameraPosition = [-2500, -4800, 3200]
view.CameraViewUp = [0, 0, 1]
view.ResetCamera(False)
Render(view)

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
sigma_map = GetColorTransferFunction("sigma")
sigma_map.ApplyPreset("Viridis", True)
sigma_map.AutomaticRescaleRangeMode = "Never"
positive_sigma = horizontal_sigma[horizontal_sigma > 0]
sigma_map.RescaleTransferFunction(10 ** np.floor(np.log10(positive_sigma.min())), 10 ** np.ceil(np.log10(positive_sigma.max())))  # whole decades around the data
sigma_map.MapControlPointsToLogSpace()
sigma_map.UseLogScale = 1
sigma_map.Discretize = 1
sigma_map.NumberOfTableValues = 10
cut_display.SetScalarBarVisibility(padding_view, True)
sigma_bar = GetScalarBar(sigma_map, padding_view)
sigma_bar.Title = "sigma, x and y edges (S/m)"
sigma_bar.ComponentTitle = ""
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

label_axes(padding_view)
Render(padding_view)
padding_view.CameraFocalPoint = [center_x, center_y, 0]
padding_view.CameraPosition = [-2500, -4800, 3200]
padding_view.CameraViewUp = [0, 0, 1]
padding_view.ResetCamera(False)
Render(padding_view)

SetActiveView(view)
SaveState(os.path.join(folder, "fields.pvsm"))

# deleting the views releases their textures, otherwise VTK warns about leaked textures at exit
for each_view in list(GetViews()):
    Delete(each_view)
