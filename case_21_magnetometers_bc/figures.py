import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import BoundaryNorm

import main

plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})

volts_per_kilometer_per_volt_per_meter = 1e3
nanotesla_per_tesla = 1e9
color_bin_count = 10

os.chdir(os.path.dirname(os.path.abspath(__file__)))
os.makedirs("results/figures", exist_ok=True)
reference = np.load("results/reference.npz")
reconstructed = np.load("results/reconstructed.npz")
inversion = np.load("results/inversion.npz")
measurement_times = inversion["measurement_steps"] * main.time_step
surface_index = (
    main.pml_size
    + main.create_ground_conductivity(
        main.conductivity_file,
        main.domain_shape,
        main.cell_size,
        main.projection_center_latitude,
        main.projection_center_longitude,
        main.projection_scale_factor,
        main.earth_radius,
    ).shape[2]
)
physical = (
    slice(main.pml_size, main.pml_size + main.domain_shape[0]),
    slice(main.pml_size, main.pml_size + main.domain_shape[1]),
)
physical_domain = (
    (...,) + physical + (slice(main.pml_size, main.pml_size + main.domain_shape[2]),)
)
cell_km = main.cell_size / 1e3


def horizontal_electric_field(run, time_index):
    """|(E_x, E_y)| (V/km) at the centres of the surface cells of the physical domain."""
    electric_x, electric_y = run["E"][time_index, :2, :, :, surface_index]
    cell_x = (electric_x[:-1, :-1] + electric_x[:-1, 1:]) / 2  # (i + 1/2, j + 1/2)
    cell_y = (electric_y[:-1, :-1] + electric_y[1:, :-1]) / 2
    return volts_per_kilometer_per_volt_per_meter * np.hypot(cell_x, cell_y)[physical]


def vertical_magnetic_field(run, time_index):
    """B_z (nT) at the centres of the surface cells of the physical domain."""
    return nanotesla_per_tesla * run["B"][time_index, 2, :, :, surface_index][physical]


def show_map(axes, values, value_range, title, colorbar_label):
    edges = np.linspace(*value_range, color_bin_count + 1)
    extent_km = (0, main.domain_x_length / 1e3, 0, main.domain_y_length / 1e3)
    image = axes.imshow(
        values.T,
        origin="lower",
        extent=extent_km,
        cmap="viridis",
        norm=BoundaryNorm(edges, 256),
    )
    axes.plot(
        (inversion["station_nodes"][:, 0] - main.pml_size + 0.5) * cell_km,
        (inversion["station_nodes"][:, 1] - main.pml_size + 0.5) * cell_km,
        "w.",
        markersize=6,
    )
    axes.set_title(title)
    axes.set_xlabel(r"$x$ (km)")
    axes.set_ylabel(r"$y$ (km)")
    plt.colorbar(image, ax=axes, label=colorbar_label, ticks=edges[::2])


# surface maps at the peak of the pulse, t = T/2
peak_index = main.measurement_count // 2 - 1
figure, axes_grid = plt.subplots(2, 3, figsize=(10, 6.4))
for axes_row, field, unit, symbol in [
    (axes_grid[0], horizontal_electric_field, "V/km", r"|(E_x, E_y)|"),
    (axes_grid[1], vertical_magnetic_field, "nT", r"B_z"),
]:
    reference_values = field(reference, peak_index)
    reconstructed_values = field(reconstructed, peak_index)
    shared_range = (
        min(reference_values.min(), reconstructed_values.min()),
        max(reference_values.max(), reconstructed_values.max()),
    )
    difference = reconstructed_values - reference_values
    show_map(
        axes_row[0], reference_values, shared_range, "reference", f"${symbol}$ ({unit})"
    )
    show_map(
        axes_row[1],
        reconstructed_values,
        shared_range,
        "reconstructed",
        f"${symbol}$ ({unit})",
    )
    show_map(
        axes_row[2],
        difference,
        (difference.min(), difference.max()),
        "reconstructed $-$ reference",
        f"difference ({unit})",
    )
figure.suptitle(f"Surface, $t = {measurement_times[peak_index]:.2f}$ s")
figure.tight_layout()
figure.savefig("results/figures/surface_maps.pdf")

# differences over time, divided by the largest reference norm
figure, axes = plt.subplots(figsize=(4.5, 3))
for region_label, line_style in [("physical domain", "-"), ("ground", "--")]:
    for name, color in [("E", "tab:orange"), ("B", "tab:blue")]:
        if region_label == "ground":
            reconstructed_values, reference_values = (
                main.ground_values(
                    fields[name], surface_index, name, main.pml_size, main.domain_shape
                )
                for fields in (reconstructed, reference)
            )
        else:
            reconstructed_values, reference_values = (
                fields[name][physical_domain] for fields in (reconstructed, reference)
            )
        errors = (
            main.norms_per_time(reconstructed_values - reference_values)
            / main.norms_per_time(reference_values).max()
        )
        axes.semilogy(
            measurement_times,
            errors,
            line_style,
            color=color,
            label=f"${name}$, {region_label}",
        )
axes.set_xlabel(r"$t$ (s)")
axes.set_ylabel("difference from the reference")
axes.legend()
figure.tight_layout()
figure.savefig("results/figures/differences_in_time.pdf")
print("figures in results/figures/")
