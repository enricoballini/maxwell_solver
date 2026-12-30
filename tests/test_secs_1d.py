"""The 1D SECS of case 24 against a direct integration: a Gaussian east-west current, written as a
sum of narrow elementary systems, gives the current back and the magnetic field of the Biot-Savart
integral over the sphere."""

import os
import sys

import numpy as np

case_folder = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "case_24_IMAGE_equivalent_currents",
)
sys.path.insert(0, case_folder)
import secs_1d

station_latitudes = np.array([62.0, 66.0, 68.0, 73.0])


def gaussian_current(latitudes: np.ndarray) -> np.ndarray:
    """1 A/m at 68 degrees, 2 degrees wide."""
    return np.exp(-((latitudes - 68) ** 2) / (2 * 2**2))


def integrate_biot_savart(station_latitude: float) -> tuple[float, float]:
    """North and downward field (T) on the ground at longitude 0 of gaussian_current."""
    latitude_step, longitude_step = 0.05, 0.1  # degrees
    latitudes = np.arange(58, 78, latitude_step) + latitude_step / 2
    longitudes = np.radians(np.arange(-180, 180, longitude_step))
    latitude, longitude = np.meshgrid(np.radians(latitudes), longitudes, indexing="ij")

    source_position = secs_1d.ionosphere_radius * np.stack(
        [
            np.cos(latitude) * np.cos(longitude),
            np.cos(latitude) * np.sin(longitude),
            np.sin(latitude),
        ],
        axis=-1,
    )
    eastward = np.stack(
        [-np.sin(longitude), np.cos(longitude), np.zeros_like(longitude)], axis=-1
    )
    current = gaussian_current(np.degrees(latitude))[..., np.newaxis] * eastward
    area = (
        secs_1d.ionosphere_radius**2
        * np.cos(latitude)
        * np.radians(latitude_step)
        * np.radians(longitude_step)
    )

    station = np.radians(station_latitude)
    up = np.array([np.cos(station), 0, np.sin(station)])
    north = np.array([-np.sin(station), 0, np.cos(station)])
    separation = secs_1d.earth_radius * up - source_position
    distance = np.linalg.norm(separation, axis=-1)
    integrand = np.cross(current, separation) * (area / distance**3)[..., np.newaxis]
    field = secs_1d.vacuum_permeability / (4 * np.pi) * integrand.sum(axis=(0, 1))
    return field @ north, -field @ up


pole_latitudes, amplitudes = secs_1d.expand_current(gaussian_current)

check_latitudes = np.array([64.0, 67.0, 68.0, 70.0])
current = (
    secs_1d.compute_current_matrix(check_latitudes, pole_latitudes) @ amplitudes
)
np.testing.assert_allclose(current, gaussian_current(check_latitudes), atol=2e-3)

north_matrix, down_matrix = secs_1d.compute_ground_field_matrices(
    station_latitudes, pole_latitudes, legendre_term_count=2000
)
series = np.column_stack([north_matrix @ amplitudes, down_matrix @ amplitudes])
integrated = np.array([integrate_biot_savart(lat) for lat in station_latitudes])
relative_difference = np.abs(series - integrated).max() / np.abs(integrated).max()
print(f"largest field difference {relative_difference:.1e} of the largest field")
assert relative_difference < 2e-3

print("passed")
