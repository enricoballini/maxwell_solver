from pdb import set_trace as st

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import postprocess

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})

wave_speed = 1 / np.sqrt(
    main.vacuum_permeability * main.relative_permittivity[0] * main.vacuum_permittivity
)
front_reach = wave_speed * main.run_time
height = np.linspace(-1.1 * front_reach, 1.1 * front_reach, 2201)

figure, (K_axes, E_axes, B_axes) = plt.subplots(1, 3, figsize=(6.6, 2.2), layout="constrained")
ramp_time = np.linspace(0, main.run_time, 200)
K_axes.plot(ramp_time * 1e3, main.sheet_current(ramp_time), color="black")
for time_fraction, label, line_style in (
    (1 / 2, r"$t = T/2$", "-."),
    (3 / 4, r"$t = 3T/4$", "--"),
    (1, r"$t = T$", "-"),
):
    time = time_fraction * main.run_time
    K_axes.plot(time * 1e3, main.sheet_current(time), "o", color="black", markersize=4)
    electric, magnetic = postprocess.reference_solution(
        0, 0, domain.pml_width + main.sheet_z + height, time
    )
    E_axes.plot(height / 1e3, electric[0], label=label, linestyle=line_style, color="tab:orange")
    B_axes.plot(height / 1e3, magnetic[1] * 1e9, label=label, linestyle=line_style, color="tab:blue")

K_axes.set_xlabel(r"$t$ (ms)")
K_axes.set_ylabel(r"$K$ (A/m)")
E_axes.set_ylabel(r"$E_x$ (V/m)")
B_axes.set_ylabel(r"$B_y$ (nT)")
for axes in (E_axes, B_axes):
    axes.axvline(0, color="gray", linewidth=0.8, linestyle=":")
    axes.set_xlabel(r"$z - z_0$ (km)")
    axes.set_xlim(height[0] / 1e3, height[-1] / 1e3)
for axes in (K_axes, E_axes, B_axes):
    axes.grid(alpha=0.3)
K_axes.legend(
    handles=[
        matplotlib.lines.Line2D([], [], color="black", linestyle=line.get_linestyle(), label=line.get_label())
        for line in E_axes.get_lines()
        if not line.get_label().startswith("_")
    ],
    loc="upper left",
)
figure.savefig("results/figures/sheet_ramp_exact.pdf")
