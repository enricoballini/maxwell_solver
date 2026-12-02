import os
import sys

import numpy as np
from paraview import servermanager
from paraview.simple import (
    AssignViewToLayout,
    ColorBy,
    CreateLayout,
    CreateView,
    GetAnimationScene,
    GetColorTransferFunction,
    GetScalarBar,
    Glyph,
    Hide,
    OpenDataFile,
    Render,
    SaveState,
    Slice,
    Show,
    a3DText,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after GICpostprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source, at the last time step. E and B: outline of the volume, white arrows (direction only,
# fixed length) at about 1000 points spread in the volume, and a horizontal slice on the first node plane with z >= 0 (E at z = 0, B at z = 5 km), log colour scale from 1% to 99% of the nonzero values.
# Axes with ticks in km (z = 0 at the ground).
# The grids are loaded but hidden.
# The center of the map projection (config.py): white vertical line from the ground, labelled with its latitude and longitude.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
import config  # noqa: E402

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
    Text=f"{config.projection_center_latitude} N, {config.projection_center_longitude} E",
)
label_display = Show(label, view)
label_display.Scale = [80, 80, 80]
label_display.AmbientColor = label_display.DiffuseColor = [1.0, 1.0, 1.0]
label_display.Ambient, label_display.Diffuse = 1.0, 0.0
label_display.Orientation = [90, 0, 0]
label_display.Translation = [center_bounds[0], center_bounds[2], center_bounds[5] + 40]

view.AxesGrid.Visibility = 1
view.AxesGrid.XTitle, view.AxesGrid.YTitle, view.AxesGrid.ZTitle = "x (km)", "y (km)", "z (km)"
for axis in "XYZ":
    setattr(view.AxesGrid, f"{axis}TitleFontSize", 16)
    setattr(view.AxesGrid, f"{axis}LabelFontSize", 14)
Render(view)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
view.CameraFocalPoint = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0]
view.CameraPosition = [-2500, -4800, 3200]
view.CameraViewUp = [0, 0, 1]
view.ResetCamera(False)
Render(view)
SaveState(os.path.join(folder, "fields.pvsm"))
