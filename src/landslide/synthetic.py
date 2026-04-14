"""Synthetic demo data generator — produces realistic-looking conditioning
factor rasters and a landslide presence inventory with genuine signal.

Usage:
    from landslide.synthetic import generate_demo
    generate_demo("data/demo")
"""

from __future__ import annotations

import os
from typing import Tuple

import geopandas as gpd
import numpy as np
import rasterio
from rasterio.transform import from_origin, xy
from scipy.ndimage import gaussian_filter
from shapely.geometry import Point


# Synthetic study area — 200x200 pixels, 30 m resolution, EPSG:32633 (UTM 33N).
DEFAULT_SIZE = (200, 200)
DEFAULT_RES = 30.0
DEFAULT_ORIGIN = (500000.0, 4650000.0)  # UTM-like easting/northing
DEFAULT_CRS = "EPSG:32633"


def _smoothed_field(
    shape: Tuple[int, int], rng: np.random.Generator, sigma: float = 8.0
) -> np.ndarray:
    """Spatially correlated random field via gaussian-smoothed white noise."""
    raw = rng.standard_normal(shape)
    smooth = gaussian_filter(raw, sigma=sigma)
    # Standardize to roughly mean 0, std 1.
    smooth = (smooth - smooth.mean()) / (smooth.std() + 1e-12)
    return smooth


def _to_range(field: np.ndarray, lo: float, hi: float) -> np.ndarray:
    """Linearly rescale a standardized field to [lo, hi]."""
    fmin, fmax = field.min(), field.max()
    if fmax - fmin < 1e-12:
        return np.full_like(field, (lo + hi) / 2)
    return lo + (field - fmin) / (fmax - fmin) * (hi - lo)


def _write_tif(
    path: str, array: np.ndarray, transform, crs: str, dtype: str = "float32"
) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    profile = {
        "driver": "GTiff",
        "height": array.shape[0],
        "width": array.shape[1],
        "count": 1,
        "dtype": dtype,
        "crs": crs,
        "transform": transform,
        "compress": "lzw",
    }
    with rasterio.open(path, "w", **profile) as dst:
        dst.write(array.astype(dtype), 1)


def generate_demo(
    out_dir: str,
    size: Tuple[int, int] = DEFAULT_SIZE,
    res: float = DEFAULT_RES,
    origin: Tuple[float, float] = DEFAULT_ORIGIN,
    crs: str = DEFAULT_CRS,
    n_landslides: int = 150,
    seed: int = 42,
) -> dict:
    """Generate synthetic conditioning rasters + landslide inventory.

    Writes:
        {out_dir}/rasters/slope.tif
        {out_dir}/rasters/aspect.tif
        {out_dir}/rasters/elevation.tif
        {out_dir}/rasters/twi.tif
        {out_dir}/rasters/dist_streams.tif
        {out_dir}/rasters/lithology.tif        (categorical 1..4)
        {out_dir}/rasters/landuse.tif          (categorical 1..3)
        {out_dir}/inventory/landslides.shp

    Returns a dict with paths to the rasters folder and the inventory file.
    """
    rng = np.random.default_rng(seed)
    h, w = size
    transform = from_origin(origin[0], origin[1], res, res)

    # --- continuous fields -------------------------------------------------
    elevation = _to_range(_smoothed_field(size, rng, sigma=14), 200, 2200)
    slope = _to_range(_smoothed_field(size, rng, sigma=6), 0, 55)
    aspect = _to_range(_smoothed_field(size, rng, sigma=10), 0, 360)
    twi = _to_range(_smoothed_field(size, rng, sigma=8), 1, 18)
    dist_streams = _to_range(_smoothed_field(size, rng, sigma=10), 0, 1500)

    # --- categorical fields ------------------------------------------------
    litho_field = _smoothed_field(size, rng, sigma=12)
    lithology = np.digitize(
        litho_field, np.quantile(litho_field, [0.25, 0.5, 0.75])
    ).astype(np.int16) + 1  # codes 1..4

    landuse_field = _smoothed_field(size, rng, sigma=10)
    landuse = np.digitize(
        landuse_field, np.quantile(landuse_field, [0.4, 0.75])
    ).astype(np.int16) + 1  # codes 1..3

    rasters_dir = os.path.join(out_dir, "rasters")
    _write_tif(os.path.join(rasters_dir, "elevation.tif"), elevation, transform, crs)
    _write_tif(os.path.join(rasters_dir, "slope.tif"), slope, transform, crs)
    _write_tif(os.path.join(rasters_dir, "aspect.tif"), aspect, transform, crs)
    _write_tif(os.path.join(rasters_dir, "twi.tif"), twi, transform, crs)
    _write_tif(
        os.path.join(rasters_dir, "dist_streams.tif"), dist_streams, transform, crs
    )
    _write_tif(
        os.path.join(rasters_dir, "lithology.tif"),
        lithology,
        transform,
        crs,
        dtype="int16",
    )
    _write_tif(
        os.path.join(rasters_dir, "landuse.tif"),
        landuse,
        transform,
        crs,
        dtype="int16",
    )

    # --- landslide presence sampling --------------------------------------
    # Build a logit score biased toward high slope, low elevation, near
    # streams, high TWI, lithology class 3, land-use class 2.
    z_slope = (slope - slope.mean()) / slope.std()
    z_elev = (elevation - elevation.mean()) / elevation.std()
    z_dist = (dist_streams - dist_streams.mean()) / dist_streams.std()
    z_twi = (twi - twi.mean()) / twi.std()
    litho_effect = np.where(lithology == 3, 0.8, 0.0)
    landuse_effect = np.where(landuse == 2, 0.4, 0.0)

    logit = (
        -1.5
        + 1.6 * z_slope
        - 0.9 * z_elev
        - 1.1 * z_dist
        + 0.6 * z_twi
        + litho_effect
        + landuse_effect
    )
    prob = 1.0 / (1.0 + np.exp(-logit))

    flat_prob = prob.reshape(-1)
    flat_prob = flat_prob / flat_prob.sum()
    idx = rng.choice(flat_prob.size, size=n_landslides, replace=False, p=flat_prob)
    rows, cols = np.unravel_index(idx, prob.shape)
    xs, ys = xy(transform, list(rows), list(cols), offset="center")

    inventory_dir = os.path.join(out_dir, "inventory")
    os.makedirs(inventory_dir, exist_ok=True)
    gdf = gpd.GeoDataFrame(
        {"id": np.arange(1, len(xs) + 1)},
        geometry=[Point(x, y) for x, y in zip(xs, ys)],
        crs=crs,
    )
    inventory_path = os.path.join(inventory_dir, "landslides.shp")
    gdf.to_file(inventory_path)

    return {"rasters_dir": rasters_dir, "inventory_path": inventory_path}
