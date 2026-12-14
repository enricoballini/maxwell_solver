import numpy as np
from scipy.optimize import minimize_scalar

earth_radius = 6371008.8
center_latitude = np.radians(62.7)
center_longitude = np.radians(18.5)
half_width = 1250e3
half_height = 1400e3
latitudes = np.radians(np.arange(40, 86, 0.1))
longitudes = np.radians(np.arange(-40, 91, 0.1))
longitude_grid, latitude_grid = np.meshgrid(longitudes, latitudes)


def stereographic(latitude, longitude, scale):
    longitude_difference = longitude - center_longitude
    cosine_angle = np.sin(center_latitude) * np.sin(latitude) + np.cos(
        center_latitude
    ) * np.cos(latitude) * np.cos(longitude_difference)
    factor = earth_radius * scale * 2 / (1 + cosine_angle)
    x_east = factor * np.cos(latitude) * np.sin(longitude_difference)
    y_north = factor * (
        np.cos(center_latitude) * np.sin(latitude)
        - np.sin(center_latitude) * np.cos(latitude) * np.cos(longitude_difference)
    )
    return x_east, y_north


def transverse_mercator(latitude, longitude, scale):
    longitude_difference = longitude - center_longitude
    sine_term = np.cos(latitude) * np.sin(longitude_difference)
    x_east = earth_radius * scale * np.arctanh(sine_term)
    y_north = (
        earth_radius
        * scale
        * np.arctan2(np.tan(latitude), np.cos(longitude_difference))
    )
    return x_east, y_north


def principal_scales(projection, scale):
    step = 1e-5
    x_east, y_north = projection(latitude_grid, longitude_grid, scale)
    x_east_step, y_east_step = projection(latitude_grid, longitude_grid + step, scale)
    x_north_step, y_north_step = projection(latitude_grid + step, longitude_grid, scale)
    east_x = (x_east_step - x_east) / (earth_radius * np.cos(latitude_grid) * step)
    east_y = (y_east_step - y_north) / (earth_radius * np.cos(latitude_grid) * step)
    north_x = (x_north_step - x_east) / (earth_radius * step)
    north_y = (y_north_step - y_north) / (earth_radius * step)
    frobenius_squared = east_x**2 + east_y**2 + north_x**2 + north_y**2
    determinant = east_x * north_y - north_x * east_y
    root = np.sqrt(frobenius_squared**2 - 4 * determinant**2)
    largest = np.sqrt((frobenius_squared + root) / 2)
    smallest = np.sqrt((frobenius_squared - root) / 2)
    return x_east, y_north, largest, smallest


def evaluate(projection, scale):
    x_east, y_north, largest, smallest = principal_scales(projection, scale)
    center_x, center_y = projection(center_latitude, center_longitude, scale)
    inside = (np.abs(x_east - center_x) <= half_width) & (
        np.abs(y_north - center_y) <= half_height
    )
    scale_error = np.maximum(largest - 1, 1 - smallest)[inside]
    sphere_area = np.cos(latitude_grid)[inside]
    return (
        100 * scale_error.max(),
        100 * np.sqrt(np.average(scale_error**2, weights=sphere_area)),
        100 * (largest / smallest - 1)[inside].max(),
    )


def tuned_scale(projection):
    return minimize_scalar(
        lambda scale: evaluate(projection, scale)[0],
        bounds=(0.97, 1.0),
        method="bounded",
        options={"xatol": 1e-5},
    ).x


if __name__ == "__main__":
    lines = [f"{'projection':34s} {'max %':>7s} {'rms %':>7s} {'anisotropy %':>13s}"]
    for name, projection in (
        ("stereographic", stereographic),
        ("transverse Mercator", transverse_mercator),
    ):
        for scale in (1.0, tuned_scale(projection)):
            maximum, rms, anisotropy = evaluate(projection, scale)
            label = f"{name}, k0 = {scale:.4f}"
            lines.append(f"{label:34s} {maximum:7.2f} {rms:7.2f} {anisotropy:13.2f}")
    print("\n".join(lines))
    with open("results/scale_errors.txt", "w") as table_file:
        table_file.write("\n".join(lines) + "\n")
