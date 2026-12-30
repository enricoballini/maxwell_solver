"""1D spherical elementary current systems (SECS) of Vanhamäki, Amm and Viljanen (2003),
papers/Vanhamaki2003_EPS55_613.pdf; the equation numbers are those of the paper.

Spherical Earth, geographic latitudes in degrees. The currents flow east-west on the sphere of radius
ionosphere_radius and depend on the latitude only. One elementary system is the current of
amplitude I_0 (A) whose jump, at its "pole" latitude theta_0, separates the westward current north of
it from the eastward current south of it.
"""

from pdb import set_trace as st

import numpy as np
from scipy.special import eval_legendre, lpmv

earth_radius = 6_371_008.8  # m, as in case_25
ionosphere_height = 100_000  # m
ionosphere_radius = earth_radius + ionosphere_height  # m, R_I
vacuum_permeability = 4e-7 * np.pi  # H/m


def compute_current_matrix(
    latitudes: np.ndarray, pole_latitudes: np.ndarray
) -> np.ndarray:
    """Eastward sheet current density (A/m) at latitudes of one elementary system of 1 A at each of
    pole_latitudes, eq. (4). Shape (latitudes, poles).
    """
    colatitudes = np.radians(90 - latitudes)[:, np.newaxis]  # theta
    pole_colatitudes = np.radians(90 - pole_latitudes)[np.newaxis, :]  # theta_0
    factor = np.where(
        colatitudes < pole_colatitudes,
        -np.tan(colatitudes / 2),
        1 / np.tan(colatitudes / 2),
    )
    return factor / (2 * ionosphere_radius)


def compute_ground_field_matrices(
    latitudes: np.ndarray, pole_latitudes: np.ndarray, legendre_term_count: int
) -> tuple[np.ndarray, np.ndarray]:
    """North (X) and downward (Z) magnetic field (T) on the ground at latitudes of one elementary
    system of 1 A at each of pole_latitudes, eqs. (6) and (7). Both of shape (latitudes, poles).

    The east component is zero.
    """
    degrees = np.arange(1, legendre_term_count + 1)  # l
    cos_colatitudes = np.cos(np.radians(90 - latitudes))[:, np.newaxis]
    cos_pole_colatitudes = np.cos(np.radians(90 - pole_latitudes))[np.newaxis, :]

    radius_ratio_powers = (earth_radius / ionosphere_radius) ** degrees  # (r / R_I)^l
    pole_terms = eval_legendre(degrees[:, np.newaxis], cos_pole_colatitudes)
    radial_terms = eval_legendre(degrees, cos_colatitudes)  # P_l
    # P_l^1 with the Condon-Shortley phase, as the paper
    southward_terms = lpmv(1, degrees, cos_colatitudes)

    factor = vacuum_permeability / (2 * earth_radius)  # mu_0 I_0 / (2 r)
    radial_field = factor * (radial_terms * radius_ratio_powers) @ pole_terms  # B_r
    southward_field = (  # B_theta
        factor * (southward_terms * radius_ratio_powers / degrees) @ pole_terms
    )
    return -southward_field, -radial_field


def expand_current(current_function) -> tuple[np.ndarray, np.ndarray]:
    """Pole latitudes (degrees) and amplitudes (A) of narrow elementary systems whose sum is the
    eastward current current_function(latitudes) (A/m), Sec. 4.

    The current must vanish south of 40 degrees.
    """
    edge_latitudes = np.linspace(40, 90, 1001)  # one system between two edges
    # sin(theta) J; by eq. (4) the amplitude of a system is R_I times its jump
    sin_theta_current = np.cos(np.radians(edge_latitudes)) * current_function(
        edge_latitudes
    )
    amplitudes = ionosphere_radius * (sin_theta_current[:-1] - sin_theta_current[1:])
    pole_latitudes = (edge_latitudes[:-1] + edge_latitudes[1:]) / 2
    return pole_latitudes, amplitudes
