import os
import sys
from pdb import set_trace as st

from paraview.simple import AssignViewToLayout, CreateLayout, CreateView, SaveState

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# E of every saved step, shown as a slice through the domain center, at the last time step.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(case_folder))
from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
view = CreateView("RenderView")
AssignViewToLayout(view=view, layout=CreateLayout("Layout #1"), hint=0)
sources, displays, last_time = paraview_scene.open_sources(view, folder, {"E": "E.pvd"}, hidden_names=[])

paraview_scene.show_slice(view, sources["E"], "E", [0.5, 0.5, 0.5], [0, 0, 1])
paraview_scene.label_axes(view)
SaveState(os.path.join(folder, "fields.pvsm"))
