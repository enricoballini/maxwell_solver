import os

import domain
import main
import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")
plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.size": 8})


def load_samples(space_refinement, time_refinement):
    run = np.load(f"results/run_space{space_refinement}_time{time_refinement}.npz")
    return np.stack([run["E"], run["B"]], axis=1)  # (sample, E or B, component, y, z)


def error_contributions():
    """e(cell size, time step) = C1 cell size^2 + C2 time step^2: e stagnates at C1 cell size^2
    as the time step falls; C2 from the drop between the largest and the smallest time step."""
    factors = np.array(main.time_refinement_factors)
    figure, all_axes = plt.subplots(
        1, 2, figsize=(4.5, 1.9), sharey=True, layout="constrained"
    )
    print("errors against the exact solution:")
    shades = np.linspace(0.45, 0.85, len(main.space_refinements))
    field_colormaps = (plt.cm.Oranges, plt.cm.Blues)
    for space_refinement, shade in zip(main.space_refinements, shades):
        cell_size = domain.cell_size / space_refinement
        time_steps = main.time_step / (factors * space_refinement)
        errors = np.array(
            [
                main.relative_errors(
                    load_samples(space_refinement, factor * space_refinement),
                    main.exact_samples(space_refinement),
                )
                for factor in factors
            ]
        ).T  # (E or B, time step)
        plateau = errors[:, -1]
        space_constant = plateau / cell_size**2
        time_constant = (errors[:, 0] - plateau) / (
            time_steps[0] ** 2 - time_steps[-1] ** 2
        )
        for time_step, error in zip(time_steps, errors.T):
            print(
                f"cell size {cell_size / 1e3:g} km, time step {time_step * 1e6:.3g} us:"
                f" E error {error[0]:.4e}, B error {error[1]:.4e}"
            )
        for field, name in enumerate("EB"):
            print(
                f"    {name}: C1 = {space_constant[field]:.2e} 1/m^2,"
                f" C2 = {time_constant[field]:.2e} 1/s^2,"
                f" space part / time part at the largest time step"
                f" {plateau[field] / (time_constant[field] * time_steps[0] ** 2):.1f}"
            )
            axes = all_axes[field]
            color = field_colormaps[field](shade)
            (line,) = axes.loglog(
                time_steps * 1e6,
                errors[field],
                "o-",
                color=color,
                markersize=3,
                label=rf"$\Delta = {cell_size / 1e3:g}$ km",
            )
            axes.axhline(plateau[field], color=line.get_color(), linestyle="--")
    for axes, name in zip(all_axes, ("E", "B")):
        axes.set_title(rf"$\mathbf{{{name}}}$", fontsize=8)
        axes.set_xlabel(r"$\Delta t$ ($\mu$s)")
        axes.grid(True, which="major")
    all_axes[0].set_ylabel(r"$e$")
    all_axes[1].legend(fontsize=7, loc="center right")
    os.makedirs("results/figures", exist_ok=True)
    figure.savefig("results/figures/error_contributions.pdf")


if __name__ == "__main__":
    os.chdir(os.path.dirname(os.path.abspath(__file__)))
    error_contributions()
