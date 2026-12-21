import glob
import os
import sys
from pdb import set_trace as st

import numpy as np
from paraview import servermanager
from paraview.simple import (
    AssignViewToLayout,
    CreateLayout,
    CreateView,
    GetColorTransferFunction,
    ResetSession,
    SaveState,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/space<m>/fields_space<m>.pvsm for every refinement m, the file to open (File > Load State).
# Every file of a folder is a separate source, shown at the last time step. Slices with a linear color scale from 0 to their maximum:
# E across x, B across y, J on the current sheet; E and B also as white arrows of length proportional to the field. The grids are loaded but hidden.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(case_folder))
from utils import paraview_scene  # noqa: E402


def write_state(folder: str) -> None:
    view = CreateView("RenderView")
    AssignViewToLayout(view=view, layout=CreateLayout("Layout #1"), hint=0)
    sources, _, last_time = paraview_scene.open_sources(
        view,
        folder,
        {
            "E": "E.pvd",
            "B": "B.pvd",
            "J": "J.pvd",
            "sigma": "sigma.vti",
            "primal_grid": "primal_grid.vtp",
            "dual_grid": "dual_grid.vtp",
            "domain_box": "domain_box.vtp",
            "pml_outer_box": "pml_outer_box.vtp",
        },
        hidden_names=["primal_grid", "dual_grid"],
    )

    for name, unit, normal in [
        ("E", "V/km", [1, 0, 0]),
        ("B", "nT", [0, 1, 0]),
        ("J", r"A/m$^2$", [0, 0, 1]),
    ]:
        sources[name].UpdatePipeline(last_time)
        bounds = servermanager.Fetch(sources[name]).GetBounds()
        plane, plane_display = paraview_scene.show_slice(view, sources[name], name, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0], normal)
        plane.UpdatePipeline(last_time)
        slice_data = servermanager.Fetch(plane).GetPointData().GetArray(name)
        maximum_magnitude = np.linalg.norm(vtk_to_numpy(slice_data), axis=1).max()
        scalar_bar = paraview_scene.set_color_scale(view, name, f"|{name}| ({unit})", [0.0, maximum_magnitude], log_scale=False, bin_count=10)
        scalar_bar.TitleFontSize, scalar_bar.LabelFontSize = 16, 14
        if name == "J":
            plane_display.Opacity = 0.4

    for name in ["E", "B"]:
        data = servermanager.Fetch(sources[name])
        bounds = data.GetBounds()
        maximum_magnitude = np.linalg.norm(vtk_to_numpy(data.GetPointData().GetArray(name)), axis=1).max()
        paraview_scene.add_arrows(view, sources[name], name, name, scale_factor=(bounds[3] - bounds[2]) / 15 / maximum_magnitude, maximum_sample_count=1000)

    GetColorTransferFunction("pml").ApplyPreset("Viridis", True)

    paraview_scene.label_axes(view)
    bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
    center = [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, (bounds[4] + bounds[5]) / 2]
    paraview_scene.set_camera(view, center, np.add(center, np.multiply([1.0, -0.8, 0.6], 3 * (bounds[3] - bounds[2]))).tolist())
    SaveState(os.path.join(folder, f"fields_{os.path.basename(folder)}.pvsm"))


for folder in sorted(glob.glob(os.path.join(case_folder, "results", "paraview", "space*"))):
    ResetSession()
    write_state(folder)
