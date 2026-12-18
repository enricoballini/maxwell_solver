import os
import sys
from pdb import set_trace as st

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils import preprocess

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})

x_limit = domain.grid.shape[0] * domain.cell_size / 1e3
y_limit = domain.grid.shape[1] * domain.cell_size / 1e3
parallels = list(range(50, 80, 5))
meridians = list(range(0, 60, 15))
latitudes = np.linspace(50, 80, 301)
longitudes = np.linspace(-30, 90, 1201)

figure, axes = plt.subplots(figsize=(3.8, 4.0), layout="constrained")
parallel_heights = []
for parallel in parallels:
    x_east, y_north = preprocess.sinusoidal_projection(
        np.full_like(longitudes, parallel), longitudes
    ).T
    axes.plot(x_east / 1e3, y_north / 1e3, color="gray", linewidth=0.8)
    parallel_heights.append(y_north[0] / 1e3)
meridian_tops = []
for meridian in meridians:
    x_east, y_north = preprocess.sinusoidal_projection(
        latitudes, np.full_like(latitudes, meridian)
    ).T
    axes.plot(
        x_east / 1e3,
        y_north / 1e3,
        color="black",
        linewidth=1.6 if meridian == 15 else 0.8,
    )
    meridian_tops.append(np.interp(y_limit, y_north / 1e3, x_east / 1e3))
axes.set_xlim(0, x_limit)
axes.set_ylim(0, y_limit)
axes.set_aspect("equal")
axes.set_xlabel(r"$x$ (km)")
axes.set_ylabel(r"$y$ (km)")
top_axes = axes.secondary_xaxis("top")
top_axes.set_xticks(meridian_tops, [rf"${meridian}^\circ$" for meridian in meridians])
top_axes.set_xlabel(r"$\lambda$")
right_axes = axes.secondary_yaxis("right")
right_axes.set_yticks(
    parallel_heights, [rf"${parallel}^\circ$" for parallel in parallels]
)
right_axes.set_ylabel(r"$\varphi$")
figure.savefig("results/figures/projection.pdf")
