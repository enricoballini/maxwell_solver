"""Shepard interpolation in space (utils/interpolation.py), without (nu_grad = 0) and with
(nu_grad = 0.1) the gradient correction, on made-up stations. One function per property.
With --plot: also a figure of the effect of nu_grad."""

import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from utils.interpolation import interpolate_in_space_shepard  # noqa: E402

exponent = 4
nu_grad_values = (0, 0.1)
tolerance = 1e-9  # the data are of order 1

# random stations in the unit square, targets also outside it
random_generator = np.random.default_rng(0)
station_positions = random_generator.random((12, 2))
station_values = random_generator.standard_normal((20, 12))  # (times, stations)
target_axis = np.linspace(-0.5, 1.5, 81)
target_positions = np.stack(np.meshgrid(target_axis, target_axis), axis=-1).reshape(-1, 2)


def test_data_are_kept():
    """F(x_s) = F_s at the stations."""
    for nu_grad in nu_grad_values:
        at_stations = interpolate_in_space_shepard(
            station_positions, station_positions, station_values, exponent, nu_grad
        )
        np.testing.assert_allclose(
            at_stations,
            station_values,
            rtol=0,
            atol=tolerance,
            err_msg=f"nu_grad = {nu_grad}",
        )


def test_bounded_extrema():
    """At every time F exceeds the data by at most nu_grad (max F - min F): no new minimum or
    maximum for nu_grad = 0."""
    data_minimum = station_values.min(axis=1)
    data_maximum = station_values.max(axis=1)
    for nu_grad in nu_grad_values:
        interpolated = interpolate_in_space_shepard(
            target_positions, station_positions, station_values, exponent, nu_grad
        )
        excess = nu_grad * (data_maximum - data_minimum) + tolerance
        message = f"nu_grad = {nu_grad}"
        assert (interpolated.min(axis=1) >= data_minimum - excess).all(), message
        assert (interpolated.max(axis=1) <= data_maximum + excess).all(), message


def test_monotonic_between_two_points():
    """From the value 0 at (0, 0) to the value 1 at (1, 0), F never decreases."""
    two_stations = np.array([[0.0, 0.0], [1.0, 0.0]])
    two_values = np.array([[0.0, 1.0]])
    segment = np.stack([np.linspace(0, 1, 1001), np.zeros(1001)], axis=-1)
    for nu_grad in nu_grad_values:
        along_segment = interpolate_in_space_shepard(
            segment, two_stations, two_values, exponent, nu_grad
        )[0]
        message = f"nu_grad = {nu_grad}"
        assert (np.diff(along_segment) >= -tolerance).all(), message
        np.testing.assert_allclose(
            along_segment[[0, -1]], [0, 1], atol=tolerance, err_msg=message
        )


def test_constant_data():
    """Constant data give the same constant everywhere."""
    constant_values = np.full((1, len(station_positions)), 3.0)
    for nu_grad in nu_grad_values:
        interpolated = interpolate_in_space_shepard(
            target_positions, station_positions, constant_values, exponent, nu_grad
        )
        np.testing.assert_allclose(
            interpolated, 3.0, atol=tolerance, err_msg=f"nu_grad = {nu_grad}"
        )


def test_change_of_unit():
    """Positions in m or in km give the same F."""
    for nu_grad in nu_grad_values:
        interpolated = interpolate_in_space_shepard(
            target_positions, station_positions, station_values, exponent, nu_grad
        )
        interpolated_other_unit = interpolate_in_space_shepard(
            1e3 * target_positions,
            1e3 * station_positions,
            station_values,
            exponent,
            nu_grad,
        )
        np.testing.assert_allclose(
            interpolated_other_unit,
            interpolated,
            rtol=0,
            atol=tolerance,
            err_msg=f"nu_grad = {nu_grad}",
        )


def plot_nu_grad_effect():
    """Figure, not a test: F along a line through 5 stations, for some values of nu_grad."""
    import matplotlib.pyplot as plt

    x_stations = np.array([0.0, 1.0, 2.0, 3.5, 4.0])
    values = np.array([0.0, 2.0, 3.0, 1.0, 1.5])
    x = np.linspace(-1, 5, 1001)
    stations = np.stack([x_stations, np.zeros_like(x_stations)], axis=-1)
    targets = np.stack([x, np.zeros_like(x)], axis=-1)

    figure, axes = plt.subplots(figsize=(9, 5))
    for nu_grad in (0, 0.1, 1):
        interpolated = interpolate_in_space_shepard(
            targets, stations, values[None, :], exponent, nu_grad
        )[0]
        axes.plot(x, interpolated, label=rf"$\nu_{{\mathrm{{grad}}}}$ = {nu_grad}")
    axes.plot(x_stations, values, "ko", label="data")
    for bound in (values.min(), values.max()):
        axes.axhline(bound, color="gray", linestyle="--", linewidth=0.8)
    axes.set_xlabel("x")
    axes.set_ylabel("F")
    axes.set_title(f"Shepard, p = {exponent} (dashed: min and max of the data)")
    axes.legend()
    figure_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "nu_grad_effect.png")
    figure.savefig(figure_file, dpi=150, bbox_inches="tight")
    print("figure written to", figure_file)


if __name__ == "__main__":
    test_data_are_kept()
    test_bounded_extrema()
    test_monotonic_between_two_points()
    test_constant_data()
    test_change_of_unit()
    print("test_interpolation passed")
    if "--plot" in sys.argv:
        plot_nu_grad_effect()
