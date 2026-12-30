"""Test 3, the code check: the artificial currents of Vanhamäki, Amm and Viljanen (2003), Sec. 4.

Gaussian currents (eq. 10) give a north field at the chain stations, the 1D SECS gives the currents
back, and their error (eq. 11) is compared with Table 1 and with the curves of Fig. 3.
"""

import os
from pdb import set_trace as st

import matplotlib.pyplot as plt
import numpy as np
import secs_1d
from figure_style import (
    add_sources_footer,
    grid_color,
    paper_url,
    reference_color,
    tex,
    this_code_color,
    use_latex_if_installed,
)
from image_data import case_folder, read_data
from main import compute_equivalent_currents
from preprocess_baselines import chain_station_codes

# the jets of the four cases: A (A/m), L (degrees), D (degrees) of eq. (10). The paper does not print
# them: they are read from the vector curves of Fig. 3, which these values fit within 0.005 A/m
test_cases = {
    "A": [(1.0, 68.0, 5.0)],
    "B": [(1.0, 72.5, 2.0)],
    "C": [(1.0, 66.0, 1.0), (-1.0, 76.0, 2.0)],
    "D": [(1.0, 66.0, 5.0), (-1.0, 77.0, 2.0)],
}
paper_errors = {"A": 0.5, "B": 3.8, "C": 5.6, "D": 1.9}  # %, Table 1, 1D SECS
paper_curves_file = "data/Vanhamaki2003_Fig3_1DSECS.csv"
data_term_count = 2000  # terms of the series for the artificial data
figure_file = "results/figures/synthetic_currents.pdf"
true_current_color = "gray"
difference_limit = 0.05  # A/m, of the panels this code - reference


def gaussian_current(latitudes: np.ndarray, jets: list) -> np.ndarray:
    """Eastward sheet current density (A/m), eq. (10)."""
    return sum(
        amplitude * np.exp(-((latitudes - center) ** 2) / (2 * width**2))
        for amplitude, center, width in jets
    )


def compute_error(current: np.ndarray, original: np.ndarray) -> float:
    """Error (%) of eq. (11): mean |current - original| over the latitudes / max |original|."""
    return 100 * np.mean(np.abs(current - original)) / np.abs(original).max()


if __name__ == "__main__":
    os.chdir(case_folder)
    os.makedirs("results/figures", exist_ok=True)

    _, station_codes, all_latitudes, _ = read_data()
    station_latitudes = all_latitudes[
        [station_codes.index(code) for code in chain_station_codes]
    ]
    paper_table = np.loadtxt(paper_curves_file, delimiter=",")
    paper_latitudes = paper_table[:, 0]

    use_latex_if_installed()
    # per case the currents and below them this code - reference; cases A, B above C, D
    figure, axes = plt.subplots(
        4,
        2,
        figsize=(11, 9),
        sharex=True,
        height_ratios=[3, 1, 3, 1],
        layout="constrained",
    )

    print(
        "error (%) of eq. (11)\n"
        "case  Table 1  paper's curve  this code   largest difference from paper's curve (A/m)"
    )
    for case_index, (case_name, jets) in enumerate(test_cases.items()):
        # artificial data: the current as a sum of narrow elementary systems, Sec. 4
        pole_latitudes, amplitudes = secs_1d.expand_current(
            lambda latitudes: gaussian_current(latitudes, jets)
        )
        north_matrix, _ = secs_1d.compute_ground_field_matrices(
            station_latitudes, pole_latitudes, data_term_count
        )
        north_field = north_matrix @ amplitudes

        latitudes, current, _ = compute_equivalent_currents(
            station_latitudes, north_field
        )
        paper_current = paper_table[:, 1 + case_index]
        difference = np.interp(paper_latitudes, latitudes, current) - paper_current
        error = compute_error(current, gaussian_current(latitudes, jets))
        print(
            f"{case_name:4s}  {paper_errors[case_name]:7.1f}  "
            f"{compute_error(paper_current, gaussian_current(paper_latitudes, jets)):13.1f}  "
            f"{error:9.1f}   {np.abs(difference).max():.3f}"
        )
        assert np.abs(difference).max() < difference_limit, "outside the lower panel"

        row, column = 2 * (case_index // 2), case_index % 2
        current_axis, difference_axis = axes[row, column], axes[row + 1, column]
        fine_latitudes = np.linspace(55, 82, 500)
        current_axis.plot(
            fine_latitudes,
            gaussian_current(fine_latitudes, jets),
            color=true_current_color,
            linewidth=0.8,
            label="true current of the test, eq. (10)",
        )
        current_axis.plot(
            paper_latitudes,
            paper_current,
            "o",
            color=reference_color,
            markersize=5,
            label="Reference: 1D SECS of the paper, Fig. 3",
        )
        current_axis.plot(
            latitudes,
            current,
            color=this_code_color,
            linewidth=1.5,
            label="This code: 1D SECS",
        )
        current_axis.set_title(
            tex(
                f"case {case_name}: error {error:.1f} % "
                f"(reference, Table 1: {paper_errors[case_name]:.1f} %)"
            )
        )
        difference_axis.plot(
            paper_latitudes, difference, "o-", color="black", markersize=3
        )
        difference_axis.set_ylim(-difference_limit, difference_limit)

        for axis in (current_axis, difference_axis):
            for station_latitude in station_latitudes:
                axis.axvline(
                    station_latitude, color=grid_color, linewidth=0.8, zorder=0
                )
            axis.axhline(0, color="gray", linewidth=0.5, zorder=0)
            axis.set_xlim(55, 82)
    for axis in axes[-1]:
        axis.set_xlabel("latitude (degrees); thin lines: chain stations")
    for row in (0, 2):
        axes[row, 0].set_ylabel("eastward current (A/m)")
        axes[row + 1, 0].set_ylabel("this code -\nreference (A/m)")
    figure.legend(
        *axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncols=3
    )
    add_sources_footer(
        figure,
        [
            (
                "Reference: Vanhamäki, Amm, Viljanen (2003), Earth Planets Space 55, 613, "
                "Fig. 3, read from the PDF",
                paper_url,
            )
        ],
    )
    figure.savefig(figure_file)
    print(f"written {figure_file}")
