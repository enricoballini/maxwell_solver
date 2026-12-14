import time
from pathlib import Path
from pdb import set_trace as st

import numpy as np

from config import (
    cell_size,
    conductivity_for_Ex_Ey,
    conductivity_for_Ez,
    line_current,
    line_y_index,
    line,
    nodes_x,
    nodes_y,
    nodes_z,
    time_step,
    time_steps,
    vacuum_permeability,
)
from fdtd import (
    E_update_coefficients,
    cpml_profiles,
    curl_matrix_parts,
    curl_with_pml,
    updated_nodes,
)


def print_progress_and_save_E(step, start_time, E, saved_steps, saved_E):
    print(
        f"step {step}/{time_steps}, elapsed {time.time() - start_time:.1f} s",
        flush=True,
    )
    saved_steps.append(step)
    saved_E.append(E.copy())


shape = (nodes_x, nodes_y, nodes_z)
E, H = np.zeros((3, *shape)), np.zeros((3, *shape))
E_decay, curl_H_coefficient = E_update_coefficients(
    time_step,
    relative_permittivity=[np.ones(shape)] * 3,
    conductivity=[conductivity_for_Ex_Ey, conductivity_for_Ex_Ey, conductivity_for_Ez],
)
updated_H, updated_E = updated_nodes(shape)
curl_E_parts = curl_matrix_parts(shape, cell_size)
curl_H_parts = [part.T for part in curl_E_parts]
H_pml_profiles, E_pml_profiles = cpml_profiles(shape, cell_size, time_step)
H_pml_memory, E_pml_memory = np.zeros((3, 3, *shape)), np.zeros((3, 3, *shape))
saved_steps, saved_E = [], []


start_time = time.time()
for step in range(time_steps):
    curl_E = curl_with_pml(curl_E_parts, E, H_pml_profiles, H_pml_memory)
    H[updated_H] -= (time_step / vacuum_permeability * curl_E)[updated_H]
    curl_H = curl_with_pml(curl_H_parts, H, E_pml_profiles, E_pml_memory)
    E[updated_E] = (E_decay * E + curl_H_coefficient * curl_H)[updated_E]
    E[line] -= curl_H_coefficient[line] * line_current[step] / cell_size**2

    if step % 10 == 0:
        print_progress_and_save_E(step, start_time, E, saved_steps, saved_E)

results_folder = Path(__file__).with_name("results")
results_folder.mkdir(exist_ok=True)
np.savez(
    results_folder / f"{Path(__file__).stem.removesuffix('_gic_simulation')}_E.npz",
    cell_size=cell_size,
    time_step=time_step,
    line_current=line_current,
    line_y_index=line_y_index,
    saved_steps=saved_steps,
    E=saved_E,
)
print(f"Done in {time.time() - start_time:.1f} s")
