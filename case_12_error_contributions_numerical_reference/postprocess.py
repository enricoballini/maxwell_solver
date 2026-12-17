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
            [main.relative_errors(run, main.exact_samples(space_refinement)) for run in runs]
        ).T  # (E or B, time step)
        numerical_errors = np.array(
            [main.relative_errors(run, numerical_reference) for run in runs]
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
