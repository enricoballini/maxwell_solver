import glob
import os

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
    ResetSession,
    SaveState,
    Slice,
    Show,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/space<m>/fields_space<m>.pvsm for every refinement m, the file to open (File > Load State).
# Every file of a folder is a separate source, shown at the last time step. Slices with a linear color scale from 0 to their maximum:
# E across x, B across y, J on the current sheet; E and B also as white arrows of length proportional to the field. The grids are loaded but hidden.


def write_state(folder):
    view = CreateView("RenderView")
    AssignViewToLayout(view=view, layout=CreateLayout("Layout #1"), hint=0)
    sources = {
        name: OpenDataFile(os.path.join(folder, file_name), registrationName=name)
        for name, file_name in [
            ("E", "E.pvd"),
            ("B", "B.pvd"),
            ("J", "J.pvd"),
            ("sigma", "sigma.vti"),
            ("primal_grid", "primal_grid.vtp"),
            ("dual_grid", "dual_grid.vtp"),
            ("domain_box", "domain_box.vtp"),
            ("pml_outer_box", "pml_outer_box.vtp"),
        ]
    }
    scene = GetAnimationScene()
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.PlayMode = "Snap To TimeSteps"
    last_time = scene.TimeKeeper.TimestepValues[-1]
    scene.AnimationTime = last_time
    for source in sources.values():
        Show(source, view)
    for name in ["primal_grid", "dual_grid"]:
        Hide(sources[name], view)

    for name, unit, normal in [
        ("E", "V/km", [1, 0, 0]),
        ("B", "nT", [0, 1, 0]),
        ("J", r"A/m$^2$", [0, 0, 1]),
    ]:
        sources[name].UpdatePipeline(last_time)
        bounds = servermanager.Fetch(sources[name]).GetBounds()
        plane = Slice(registrationName=f"{name}_slice", Input=sources[name])
        plane.SliceType.Origin = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0]
        plane.SliceType.Normal = normal
        plane_display = Show(plane, view)
        ColorBy(plane_display, ("POINTS", name, "Magnitude"))
        plane_display.SetScalarBarVisibility(view, True)
        plane.UpdatePipeline(last_time)
        slice_data = servermanager.Fetch(plane).GetPointData().GetArray(name)
        color_map = GetColorTransferFunction(name)
        color_map.ApplyPreset("Viridis", True)
        color_map.Discretize = 1
        color_map.NumberOfTableValues = 10
        color_map.AutomaticRescaleRangeMode = "Never"
        color_map.RescaleTransferFunction(0.0, np.linalg.norm(vtk_to_numpy(slice_data), axis=1).max())
        if name == "J":
            plane_display.Opacity = 0.4
        scalar_bar = GetScalarBar(color_map, view)
        scalar_bar.Title = f"|{name}| ({unit})"
        scalar_bar.ComponentTitle = ""
        scalar_bar.TitleFontSize, scalar_bar.LabelFontSize = 16, 14

    for name in ["E", "B"]:
        data = servermanager.Fetch(sources[name])
        bounds = data.GetBounds()
        arrows = Glyph(registrationName=f"{name}_arrows", Input=sources[name], GlyphType="Arrow")
        arrows.OrientationArray = ["POINTS", name]
        arrows.ScaleArray = ["POINTS", name]
        arrows.GlyphMode = "Uniform Spatial Distribution (Bounds Based)"
        arrows.MaximumNumberOfSamplePoints = 1000
        arrows.ScaleFactor = (bounds[3] - bounds[2]) / 15 / np.linalg.norm(
            vtk_to_numpy(data.GetPointData().GetArray(name)), axis=1
        ).max()
        arrows_display = Show(arrows, view)
        arrows_display.ColorArrayName = ["POINTS", ""]
        arrows_display.AmbientColor = arrows_display.DiffuseColor = [1.0, 1.0, 1.0]

    GetColorTransferFunction("pml").ApplyPreset("Viridis", True)

    view.AxesGrid.Visibility = 1
    view.AxesGrid.XTitle, view.AxesGrid.YTitle, view.AxesGrid.ZTitle = "x (km)", "y (km)", "z (km)"
    for axis in "XYZ":
        setattr(view.AxesGrid, f"{axis}TitleFontSize", 16)
        setattr(view.AxesGrid, f"{axis}LabelFontSize", 14)
    Render(view)
    bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
    center = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2]
    view.CameraFocalPoint = center
    view.CameraPosition = np.add(center, np.multiply([1.0, -0.8, 0.6], 3 * (bounds[3] - bounds[2]))).tolist()
    view.CameraViewUp = [0, 0, 1]
    view.ResetCamera(False)
    Render(view)
    SaveState(os.path.join(folder, f"fields_{os.path.basename(folder)}.pvsm"))


for folder in sorted(glob.glob(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "paraview", "space*"))):
    ResetSession()
    write_state(folder)
