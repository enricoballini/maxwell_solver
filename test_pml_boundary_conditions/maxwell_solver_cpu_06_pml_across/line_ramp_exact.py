from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from line_convergence_test import exact_B_around_line, exact_Ex, run_time

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})

distance = np.geomspace(1e-6, 360e3, 3000)

figure, (E_axes, B_axes) = plt.subplots(1, 2, figsize=(6.4, 2.4), layout="constrained")
for time_fraction, label, line_style in (
    (1 / 2, r"$t = T/2$", "-."),
    (3 / 4, r"$t = 3T/4$", "--"),
    (1, r"$t = T$", "-"),
):
    time = time_fraction * run_time
    E_axes.plot(distance / 1e3, exact_Ex(distance, time), label=label, linestyle=line_style, color="tab:orange")
    B_axes.plot(
        distance / 1e3, exact_B_around_line(distance, time) * 1e6, label=label, linestyle=line_style, color="tab:blue"
    )

E_axes.set_ylabel(r"$E_x$ (V/m)")
B_axes.set_ylabel(r"$B_\theta$ ($\mu$T)")
E_axes.set_ylim(-250, 10)
B_axes.set_ylim(-0.1, 2.5)
for axes in (E_axes, B_axes):
    axes.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    axes.set_xlabel(r"$r$ (km)")
    axes.set_xlim(-8, distance[-1] / 1e3)
    axes.grid(alpha=0.3)
    axes.legend()
figure.savefig(Path(__file__).parent / "results" / "figures" / "line_ramp_exact.pdf")
