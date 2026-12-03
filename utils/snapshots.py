import os

import numpy as np
from src import fdtd


def save_fields(simulation, iteration, output_folder):
    """Saves Ex, Ey, Ez, Hx, Hy, Hz in output_folder/fields_<iteration>.npz."""
    np.savez(
        os.path.join(output_folder, f"fields_{iteration:06d}.npz"),
        step=iteration,
        **{
            name: fdtd.read_field(simulation, name)
            for name in ["Ex", "Ey", "Ez", "Hx", "Hy", "Hz"]
        },
    )


def save_surface_fields(simulation, iteration, output_folder, surface_index):
    """Saves Ex, Ey on the plane k = surface_index (file names as in save_fields)."""
    np.savez(
        os.path.join(output_folder, f"fields_{iteration:06d}.npz"),
        step=iteration,
        Ex=fdtd.read_field(simulation, "Ex")[:, :, surface_index],
        Ey=fdtd.read_field(simulation, "Ey")[:, :, surface_index],
    )
