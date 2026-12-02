import config
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 9})

wave_speed = 1 / np.sqrt(
    config.vacuum_permeability * config.relative_permittivity * config.vacuum_permittivity
)
front_reach = wave_speed * config.run_time
height = np.linspace(-1.1 * front_reach, 1.1 * front_reach, 2201)

figure, (K_axes, E_axes, B_axes) = plt.subplots(1, 3, figsize=(6.6, 2.2), layout="constrained")
ramp_time = np.linspace(0, config.run_time, 200)
K_axes.plot(ramp_time * 1e3, config.sheet_current(ramp_time), color="black")
for time_fraction, label, line_style, color_position in (
    (1 / 2, r"$t = T/2$", "-.", 0.75),
    (3 / 4, r"$t = 3T/4$", "--", 0.45),
    (1, r"$t = T$", "-", 0),
):
    time = time_fraction * config.run_time
    color = plt.cm.viridis(color_position)
    K_axes.plot(time * 1e3, config.sheet_current(time), "o", color=color, markersize=4)
    electric, magnetic = config.reference_solution(0, 0, config.sheet_z + height, time)
    line_settings = dict(label=label, linestyle=line_style, color=color)
    E_axes.plot(height / 1e3, electric[0], **line_settings)
    B_axes.plot(height / 1e3, magnetic[1] * 1e9, **line_settings)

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
K_axes.legend(*E_axes.get_legend_handles_labels(), loc="upper left")
figure.savefig("results/figures/sheet_ramp_exact.pdf")
