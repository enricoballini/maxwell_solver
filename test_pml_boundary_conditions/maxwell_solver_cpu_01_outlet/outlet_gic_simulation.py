import time
from pathlib import Path
from pdb import set_trace as st

import numpy as np
from scipy import sparse

from config import (
    cell_size,
    conductivity_for_Ex_Ey,
    conductivity_for_Ez,
    line,
    line_current,
    line_y_index,
    line_z_index,
    nodes_x,
    nodes_y,
    nodes_z,
    time_step,
    time_steps,
    vacuum_permeability,
)
from fdtd import E_update_coefficients, curl_matrices, outlet_conductivity


def print_progress_and_save_E(step, start_time, E, saved_steps, saved_E):
    print(
        f"step {step}/{time_steps}, elapsed {time.time() - start_time:.1f} s",
        flush=True,
    )
    saved_steps.append(step)
    saved_E.append(E.copy())


shape, x_face_shape = (nodes_x, nodes_y, nodes_z), (2, nodes_y, nodes_z)
E, H = np.zeros((3, *shape)), np.zeros((3, *shape))
x_face_E, x_face_H = np.zeros((2, 3, *x_face_shape)), np.zeros((2, 3, *x_face_shape))
conductivity = np.array(
    [conductivity_for_Ex_Ey, conductivity_for_Ex_Ey, conductivity_for_Ez]
)
E_decay, curl_H_coefficient = E_update_coefficients(
    time_step,
    relative_permittivity=np.ones((3, *shape)),
    conductivity=conductivity
    + outlet_conductivity(shape, cell_size, outlet_axes=(0, 1, 2)),
)
x_face_E_decay, x_face_curl_H_coefficient = E_update_coefficients(
    time_step,
    relative_permittivity=np.ones((2, 3, *x_face_shape)),
    conductivity=np.array([conductivity[:, [0, 0]], conductivity[:, [-2, -2]]])
    + outlet_conductivity(x_face_shape, cell_size, outlet_axes=(1, 2)),
)
curl_E, curl_H = curl_matrices(shape, cell_size, outlet_axes=(0, 1, 2))
x_face_curl_E, x_face_curl_H = (
    sparse.kron(sparse.eye_array(2), curl)
    for curl in curl_matrices(x_face_shape, cell_size, outlet_axes=(1, 2))
)
x_face_line = np.s_[:, 0, 0, line_y_index, line_z_index]
into_the_domain = np.array([1, -1])[:, None, None]
saved_steps, saved_E = [], []


start_time = time.time()
for step in range(time_steps):
    H -= time_step / vacuum_permeability * (curl_E @ E.ravel()).reshape(H.shape)
    x_face_H -= (
        time_step
        / vacuum_permeability
        * (x_face_curl_E @ x_face_E.ravel()).reshape(x_face_H.shape)
    )
    E = E_decay * E + curl_H_coefficient * (curl_H @ H.ravel()).reshape(E.shape)
    E[1, [0, -1]] += (
        curl_H_coefficient[1, [0, -1]] * 2 / cell_size * into_the_domain * x_face_H[:, 2, 0]
    )
    E[2, [0, -1]] -= (
        curl_H_coefficient[2, [0, -1]] * 2 / cell_size * into_the_domain * x_face_H[:, 1, 0]
    )
    E[line] -= curl_H_coefficient[line] * line_current[step] / cell_size**2
    x_face_E = x_face_E_decay * x_face_E + x_face_curl_H_coefficient * (
        x_face_curl_H @ x_face_H.ravel()
    ).reshape(x_face_E.shape)
    x_face_E[x_face_line] -= (
        x_face_curl_H_coefficient[x_face_line] * line_current[step] / cell_size**2
    )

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
