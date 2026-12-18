import glob
import os
from pdb import set_trace as st

import domain
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from utils import vtk_files

# Plots the data that main.py saves in results/ as PDFs in results/figures/:
# |E| on the plane through the domain center for the last saved step, and the maximum of |E| over time.
# Also writes E of every saved step as ParaView files in results/paraview/; paraview_state.py then writes fields.pvsm, which opens them.

matplotlib.use("Agg")  # only write the PDFs, never open plot windows
os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)
os.makedirs("results/paraview/steps", exist_ok=True)

physical_domain_slices = domain.grid.domain_nodes
center_z_idx = domain.grid.domain_start[2] + domain.grid.domain_shape[2] // 2

E_file_names = sorted(glob.glob("results/E_*.npy"))
step_indices = []
max_E_magnitude_per_step = []
time_steps = []
for E_file_name in E_file_names:
    E = np.load(E_file_name)
    E_magnitude = np.linalg.norm(E, axis=0)
    step_indices.append(int(E_file_name.removesuffix(".npy").split("_")[-1]))
    max_E_magnitude_per_step.append(E_magnitude[physical_domain_slices].max())

    E_in_physical_domain = np.moveaxis(E[(slice(None), *physical_domain_slices)], 0, -1)
    vti_file_name = f"steps/E_{step_indices[-1]:06d}.vti"
    vtk_files.write_image_data(
        f"results/paraview/{vti_file_name}",
        E_in_physical_domain.shape[:3],
        (0, 0, 0),
        (domain.cell_size,) * 3,
        {"E": E_in_physical_domain},
    )
    time_steps.append((step_indices[-1], vti_file_name))

vtk_files.write_collection("results/paraview/E.pvd", time_steps)

plt.figure()
plt.plot(step_indices, max_E_magnitude_per_step, linewidth=2)
plt.xlabel("Step")
plt.ylabel("max |E|")
plt.grid(True)
plt.savefig("results/figures/max_E_over_time.pdf")
plt.close()

last_E_magnitude = np.linalg.norm(np.load(E_file_names[-1]), axis=0)
plt.figure()
plt.imshow(
    last_E_magnitude[physical_domain_slices[0], physical_domain_slices[1], center_z_idx].T,
    origin="lower",
)
plt.colorbar(label="|E|")
plt.xlabel("x (node idx)")
plt.ylabel("y (node idx)")
plt.title(f"|E| at z center, step {step_indices[-1]}")
plt.savefig("results/figures/E_magnitude_last_step.pdf")
plt.close()
