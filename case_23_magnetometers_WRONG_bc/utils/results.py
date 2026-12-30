"""Reads the fields that the main.py of the cases save as E_<step>.npy and B_<step>.npy."""

import glob

import numpy as np


def load_field_series(folder, field_name):
    """The field field_name ("E" or "B") of every saved step in folder, shape (times, 3, *grid_shape)."""
    file_names = glob.glob(f"{folder}/{field_name}_*.npy")
    file_names.sort(key=lambda name: int(name.removesuffix(".npy").split("_")[-1]))
    return np.array([np.load(file_name) for file_name in file_names])
