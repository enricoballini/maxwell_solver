import os
from collections.abc import Iterable, Iterator, Sequence
from pdb import set_trace as st

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np
from scipy.special import i0e, i1e

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})


electric_offsets = 0.5 * np.eye(3)  # E and J components, in cells from the node
magnetic_offsets = 0.5 - electric_offsets
quadrature_points_reference_solution = 32


def reference_solution(
    x: float | np.ndarray,
    y: float | np.ndarray,
    z: float | np.ndarray,
    time: float,
) -> tuple[np.ndarray, np.ndarray]:
    """E (V/m) and B (T) of the sheet in the unbounded medium, eq:sheet-exact of the notes."""
    height = np.broadcast_to(
        z - (domain.pml_width + main.sheet_z), np.broadcast(x, y, z).shape
    )
    permittivity = main.relative_permittivity[0] * main.vacuum_permittivity
    wave_speed = 1 / np.sqrt(main.vacuum_permeability * permittivity)
    damping_rate = main.conductivity / (2 * permittivity)
    arrival_time = np.abs(height) / wave_speed

    # Gauss-Legendre quadrature of the tail over the delays from arrival_time to time
    quadrature_nodes, quadrature_weights = np.polynomial.legendre.leggauss(
        quadrature_points_reference_solution
    )
    since_arrival = np.maximum(time - arrival_time, 0)[..., None]
    delay = arrival_time[..., None] + since_arrival * (quadrature_nodes + 1) / 2
    root = np.sqrt(np.maximum(delay**2 - arrival_time[..., None] ** 2, 0))
    damping = np.exp(
        -damping_rate * (delay - root)
    )  # damping * i0e = e^(-a delay) I_0(a root)
    bessel_1_over_root = np.divide(
        damping * i1e(damping_rate * root),
        root,
        out=np.zeros_like(root),
        where=root > 0,
    )
    weighted_current = (
        main.sheet_current(time - delay) * since_arrival * quadrature_weights / 2
    )

    front = np.exp(-damping_rate * arrival_time) * main.sheet_current(time - arrival_time)
    electric, magnetic = np.zeros((2, 3, *height.shape))
    electric[0] = (
        -main.vacuum_permeability
        * wave_speed
        / 2
        * (
            front
            - damping_rate
            * np.sum(
                (damping * i0e(damping_rate * root) - delay * bessel_1_over_root)
                * weighted_current,
                axis=-1,
            )
        )
    )
    magnetic[1] = (
        -main.vacuum_permeability
        / 2
        * np.sign(height)
        * (
            front
            + damping_rate
            * arrival_time
            * np.sum(bessel_1_over_root * weighted_current, axis=-1)
        )
    )
    return electric, magnetic


def error_nodes(space_refinement: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The domain: one x node in the middle, all y and z nodes."""
    return (
        np.array(
            [
                domain.node_index(
                    domain.pml_width + domain.domain_x_length / 2, space_refinement
                )
            ]
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_y_length, space_refinement
            ),
        ),
        np.arange(
            domain.node_index(domain.pml_width, space_refinement),
            domain.node_index(
                domain.pml_width + domain.domain_z_length, space_refinement
            ),
        ),
    )


def node_positions(
    cell_size: float,
    node_indices: Sequence[np.ndarray],
    offset: np.ndarray,
) -> tuple[np.ndarray, ...]:
    return np.meshgrid(
        *[
            cell_size * (indices + shift)
            for indices, shift in zip(node_indices, offset)
        ],
        indexing="ij",
    )


def exact_samples(space_refinement: int) -> Iterator[np.ndarray]:
    refined_cell_size = domain.cell_size / space_refinement
    error_node_indices = error_nodes(space_refinement)
    for sample in range(1, main.step_count + 1):
        yield np.array(
            [
                [
                    reference_solution(
                        *node_positions(refined_cell_size, error_node_indices, offset),
                        sample * main.time_step,
                    )[field][component, 0]
                    for component, offset in enumerate(offsets)
                ]
                for field, offsets in enumerate([electric_offsets, magnetic_offsets])
            ]
        )


def relative_errors(
    samples_in_time: Iterable[np.ndarray],
    references_in_time: Iterable[np.ndarray],
) -> np.ndarray:  # e_E, e_B
    difference_maximum, reference_maximum = np.zeros(2), np.zeros(2)
    for samples, reference in zip(samples_in_time, references_in_time, strict=True):
        difference_maximum = np.maximum(
            difference_maximum,
            np.linalg.norm(samples - reference, axis=1).max(axis=(1, 2)),
        )
        reference_maximum = np.maximum(
            reference_maximum, np.linalg.norm(reference, axis=1).max(axis=(1, 2))
        )
    return difference_maximum / reference_maximum


def load_samples(space_refinement: int, time_refinement: int) -> np.ndarray:
    """E and B on the error nodes at every saved time, shape (sample, E or B, component, y, z)."""
    folder = main.results_folder(space_refinement, time_refinement)
    error_region = np.ix_(range(3), *error_nodes(space_refinement))
    return np.array(
        [
            [
                np.load(f"{folder}/{field}_{sample * time_refinement:06d}.npy", mmap_mode="r")[
                    error_region
                ][:, 0]
                for field in "EB"
            ]
            for sample in range(1, main.step_count + 1)
        ]
    )


def error_contributions() -> None:
    """Against the exact solution: e = C1 cell size^2 + C2 time step^2.
    Against the numerical solution on the same grid: e = |C2| time step^2.
    C2 from the second, C1 from the difference of the two."""
    factors = np.array(main.time_refinement_factors)
    figure, all_axes = plt.subplots(
        1, 2, figsize=(4.5, 2.2), sharey=True, layout="constrained"
    )
    shades = np.linspace(0.45, 0.85, len(main.space_refinements))
    field_colormaps = (plt.cm.Oranges, plt.cm.Blues)
    for space_refinement, shade in zip(main.space_refinements, shades):
        cell_size = domain.cell_size / space_refinement
        time_steps = main.time_step / (factors * space_refinement)
        numerical_reference = load_samples(
            space_refinement, main.numerical_reference_factor * space_refinement
        )
        runs = [load_samples(space_refinement, factor * space_refinement) for factor in factors]
        exact_errors = np.array(
            [relative_errors(run, exact_samples(space_refinement)) for run in runs]
        ).T  # (E or B, time step)
        numerical_errors = np.array(
            [relative_errors(run, numerical_reference) for run in runs]
        ).T
        time_constant = numerical_errors[:, 0] / time_steps[0] ** 2  # |C2|
        sign = np.sign(exact_errors[:, 0] - exact_errors[:, -1])
        space_constant = (
            exact_errors[:, 0] - sign * numerical_errors[:, 0]
        ) / cell_size**2
        orders = np.log2(numerical_errors[:, :-1] / numerical_errors[:, 1:])
        for time_step, exact, numerical in zip(time_steps, exact_errors.T, numerical_errors.T):
            print(
                f"cell size {cell_size / 1e3:g} km, time step {time_step * 1e6:.3g} us:"
                f" against exact E {exact[0]:.4e}, B {exact[1]:.4e};"
                f" against numerical E {numerical[0]:.4e}, B {numerical[1]:.4e}"
            )
        for field, name in enumerate("EB"):
            print(
                f"    {name}: C1 = {space_constant[field]:.2e} 1/m^2,"
                f" C2 = {sign[field] * time_constant[field]:.2e} 1/s^2,"
                f" time orders {orders[field].round(2)}"
            )
            axes = all_axes[field]
            color = field_colormaps[field](shade)
            axes.loglog(
                time_steps * 1e6, exact_errors[field], "o-", color=color, markersize=3,
                label=rf"$\Delta = {cell_size / 1e3:g}$ km",
            )
            axes.loglog(
                time_steps * 1e6, numerical_errors[field], "s:", color=color, markersize=3
            )
    for axes, name in zip(all_axes, ("E", "B")):
        axes.set_title(rf"$\mathbf{{{name}}}$", fontsize=8)
        axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
        axes.grid(True, which="major")
    all_axes[0].set_ylabel(r"$e$")
    all_axes[1].legend(fontsize=7, loc="lower right")
    os.makedirs("results/figures", exist_ok=True)
    figure.savefig("results/figures/error_contributions.pdf")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    error_contributions()
