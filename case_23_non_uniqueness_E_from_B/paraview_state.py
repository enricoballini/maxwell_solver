import glob
import os
import sys
from pdb import set_trace as st
from typing import Any

import numpy as np
from paraview.simple import (
    AssignViewToLayout,
    ColorBy,
    CreateLayout,
    CreateView,
    Delete,
    GetViews,
    Hide,
    SaveState,
    SetActiveView,
    Show,
)

# Run with ParaView's pvbatch after postprocess.py: writes results/paraview/fields.pvsm, the one file to open (File > Load State).
# Every file of results/paraview/ is a separate source; the time is t - t_1 in us, shown at the last snapshot.
# Pipeline order: the boxes and grids, then the sheet current K, then E1 and B1 (run 1), then E2 and B2 (run 2), then the differences dE = E2 - E1 and dB = B2 - B1.
# First tab "Source": the sheet current K (A/m) on the plane z = 0 with arrows along x, linear scale from 0 to its value at the last snapshot, and the boxes.
# Then one tab per case, "Case 1", "Case 2", "Difference", split in two views: |E| on the left, |B| on the right. Each view has the slice
# across x through the middle of the domain (it contains the bump of phi and the current sheet), the boxes of the physical domain and of the PML,
# and axes in km (z = 0 on the sheet); the grids are loaded but hidden.
# |E1|, |E2|, |dE| (V/km): logarithmic scale in 10 bins over decades_shown decades below the nearest power of 10 to the highest value of the run in the physical domain, the same
# scale for the three. |B1|, |B2| (nT): linear from 0 to the highest |B| of the run in the physical domain, the same scale for both.
# |dB| (nT): logarithmic scale in 10 bins over decades_shown decades below the nearest power of 10 to its highest value of the run in the physical domain.

case_folder = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, case_folder)
sys.path.insert(0, os.path.dirname(case_folder))
import domain  # noqa: E402

from utils import paraview_scene  # noqa: E402

folder = os.path.join(case_folder, "results", "paraview")
decades_shown = 8
slice_normal = [1, 0, 0]

# the plane x through the middle of the bump, inside the physical domain
middle_slice = (
    slice(None),
    domain.node_index(domain.pml_width + domain.domain_x_length / 2),
    *(
        slice(
            domain.node_index(domain.pml_width),
            domain.node_index(domain.pml_width + domain_length) + 1,
        )
        for domain_length in (domain.domain_y_length, domain.domain_z_length)
    ),
)


def load_slices(run_number: int, field_name: str) -> np.ndarray:
    """The field of every saved step on middle_slice, shape (step, component, y, z)."""
    file_names = sorted(
        glob.glob(os.path.join(case_folder, "results", f"run_{run_number}", f"{field_name}_*.npy"))
    )
    return np.array([np.load(file_name, mmap_mode="r")[middle_slice] for file_name in file_names])


def highest_magnitude(slices: np.ndarray) -> float:
    return np.linalg.norm(slices, axis=1).max()


E_slices_1, E_slices_2 = load_slices(1, "E"), load_slices(2, "E")
B_slices_1, B_slices_2 = load_slices(1, "B"), load_slices(2, "B")
highest_E = max(highest_magnitude(E_slices_1), highest_magnitude(E_slices_2)) * 1e3  # V/km
highest_B = max(highest_magnitude(B_slices_1), highest_magnitude(B_slices_2)) * 1e9  # nT
highest_dB = highest_magnitude(B_slices_2 - B_slices_1) * 1e9  # nT
E_top = 10 ** np.round(np.log10(highest_E))
dB_top = 10 ** np.round(np.log10(highest_dB))
E_range = [E_top / 10**decades_shown, E_top]
B_range = [0.0, highest_B]
dB_range = [dB_top / 10**decades_shown, dB_top]
tabs = {
    # tab: (source, scalar bar title, value range, log scale) of the left and right view
    "Case 1": [
        ("E1", "|E1| (V/km)", E_range, True),
        ("B1", "|B1| (nT)", B_range, False),
    ],
    "Case 2": [
        ("E2", "|E2| (V/km)", E_range, True),
        ("B2", "|B2| (nT)", B_range, False),
    ],
    "Difference": [
        ("dE", "|E2 - E1| (V/km)", E_range, True),
        ("dB", "|B2 - B1| (nT)", dB_range, True),
    ],
}

first_view = CreateView("RenderView")
sources, displays, last_time = paraview_scene.open_sources(
    first_view,
    folder,
    {
        "domain_box": "domain_box.vtp",
        "pml_outer_box": "pml_outer_box.vtp",
        "primal_grid": "primal_grid.vtp",
        "dual_grid": "dual_grid.vtp",
        "K": "K.pvd",
        "E1": "E1.pvd",
        "B1": "B1.pvd",
        "E2": "E2.pvd",
        "B2": "B2.pvd",
    },
    hidden_names=["primal_grid", "dual_grid"],
)
sources["dE"] = paraview_scene.add_difference(
    sources["E1"], sources["E2"], "E1", "E2", "dE"
)
sources["dB"] = paraview_scene.add_difference(
    sources["B1"], sources["B2"], "B1", "B2", "dB"
)
bounds = sources["pml_outer_box"].GetDataInformation().GetBounds()
center = [
    (bounds[0] + bounds[1]) / 2,
    (bounds[2] + bounds[3]) / 2,
    (bounds[4] + bounds[5]) / 2,
]
slice_origin = [center[0], center[1], 0]
sources["K"].UpdatePipeline(last_time)
peak_K = sources["K"].PointData["K"].GetRange(-1)[1]  # A/m


def show_boxes(view: Any) -> None:
    for name in ("domain_box", "pml_outer_box"):
        display = Show(sources[name], view)
        ColorBy(display, None)
        display.AmbientColor = display.DiffuseColor = (
            [1.0, 1.0, 0.0] if name == "pml_outer_box" else [1.0, 1.0, 1.0]
        )
        display.LineWidth = 2


def look_at_domain(view: Any) -> None:
    paraview_scene.label_axes(view)
    paraview_scene.set_camera(
        view,
        center,
        np.add(center, np.multiply([1.0, -0.8, 0.6], 3 * (bounds[3] - bounds[2]))).tolist(),
    )


source_layout = CreateLayout("Source")
AssignViewToLayout(view=first_view, layout=source_layout, hint=0)
for name in ("E1", "B1", "E2", "B2"):
    Hide(sources[name], first_view)
sheet_display = Show(sources["K"], first_view)
ColorBy(sheet_display, ("POINTS", "K", "Magnitude"))
sheet_display.SetScalarBarVisibility(first_view, True)
scalar_bar = paraview_scene.set_color_scale(
    first_view, "K", "|K| (A/m)", [0.0, peak_K], log_scale=False, bin_count=10
)
scalar_bar.TitleFontSize, scalar_bar.LabelFontSize = 16, 14
sheet_arrows = paraview_scene.add_arrows(
    first_view, sources["K"], "K", "No scale array", scale_factor=10, maximum_sample_count=100
)
sheet_arrows.AmbientColor = sheet_arrows.DiffuseColor = [0.0, 0.0, 0.0]
show_boxes(first_view)
look_at_domain(first_view)

for tab_name, views_of_tab in tabs.items():
    layout = CreateLayout(tab_name)
    layout.SplitHorizontal(0, 0.5)
    for cell, (field_name, title, value_range, log_scale) in zip((1, 2), views_of_tab):
        view = CreateView("RenderView")
        AssignViewToLayout(view=view, layout=layout, hint=cell)
        for name in ("E1", "B1", "E2", "B2"):
            Hide(sources[name], view)
        plane, plane_display = paraview_scene.show_slice(
            view, sources[field_name], field_name, slice_origin, slice_normal
        )
        scalar_bar = paraview_scene.set_color_scale(
            view, field_name, title, value_range, log_scale=log_scale, bin_count=10
        )
        scalar_bar.TitleFontSize, scalar_bar.LabelFontSize = 16, 14

        show_boxes(view)
        look_at_domain(view)

SetActiveView(first_view)
SaveState(os.path.join(folder, "fields.pvsm"))

# deleting the views releases their textures, otherwise VTK warns about leaked textures at exit
for each_view in list(GetViews()):
    Delete(each_view)
