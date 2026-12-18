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
    SaveState,
)
from vtkmodules.util.numpy_support import vtk_to_numpy

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source, at the last time step. E and B: outline of the volume, white arrows (direction only,
# fixed length) at about 1000 points spread in the volume, and a horizontal slice on the first node plane with z >= 0 (E at z = 0, B at z = 5 km), log colour scale from 1% to 99% of the nonzero values.
# Axes with ticks in km (z = 0 at the ground).
# The grids are loaded but hidden.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(case_folder))
from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
view = CreateView("RenderView")
AssignViewToLayout(view=view, layout=CreateLayout("Layout #1"), hint=0)
sources, displays, last_time = paraview_scene.open_sources(
    view,
    folder,
    {
        "E": "E.pvd",
        "B": "B.pvd",
        "line_current": "line_current.pvd",
        "sigma": "sigma.vti",
        "primal_grid": "primal_grid.vtp",
        "dual_grid": "dual_grid.vtp",
        "physical_domain_box": "physical_domain_box.vtp",
        "pml_outer_box": "pml_outer_box.vtp",
    },
    hidden_names=["primal_grid", "dual_grid"],
)

for name, unit in [("E", "V/km"), ("B", "nT")]:
    sources[name].UpdatePipeline(last_time)
    data = servermanager.Fetch(sources[name])
    magnitude = np.linalg.norm(vtk_to_numpy(data.GetPointData().GetArray(name)), axis=1)
    bounds = data.GetBounds()
    first_node_in_air = data.GetOrigin()[2] + np.ceil(-data.GetOrigin()[2] / data.GetSpacing()[2]) * data.GetSpacing()[2]
    paraview_scene.show_slice(view, sources[name], name, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, first_node_in_air], [0, 0, 1])
    paraview_scene.set_color_scale(view, name, f"|{name}| ({unit})", np.percentile(magnitude[magnitude > 0], [1, 99]), log_scale=True, bin_count=None)
    paraview_scene.add_arrows(view, sources[name], name, "No scale array", scale_factor=40, maximum_sample_count=1000)

displays["line_current"].LineWidth = 3
displays["line_current"].SetScalarBarVisibility(view, True)
current_range = [0.0, paraview_scene.value_range_over_time(sources["line_current"], "current")[1]]
paraview_scene.set_color_scale(view, "current", "current (A)", current_range, log_scale=False, bin_count=None)
GetColorTransferFunction("pml").ApplyPreset("Viridis", True)

paraview_scene.label_axes(view)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
paraview_scene.set_camera(view, [(bounds[0] + bounds[1]) / 2, (bounds[2] + bounds[3]) / 2, 0], [-2500, -4800, 3200])
SaveState(os.path.join(folder, "fields.pvsm"))
