"""Presence/absence point sampling for logistic regression training."""

from __future__ import annotations

from typing import Optional

import geopandas as gpd
import numpy as np
import pandas as pd
from rasterio.transform import xy
from shapely.geometry import Point


def _pixel_centers(valid_mask: np.ndarray, transform) -> np.ndarray:
    """Return (N, 2) array of (x, y) world coordinates for every valid pixel."""
    rows, cols = np.where(valid_mask)
    xs, ys = xy(transform, rows, cols, offset="center")
    return np.column_stack([np.asarray(xs), np.asarray(ys)])


def generate_absence_points(
    presence_gdf: gpd.GeoDataFrame,
    valid_mask: np.ndarray,
    transform,
    crs,
    buffer_m: float = 500.0,
    n: Optional[int] = None,
    seed: int = 42,
) -> gpd.GeoDataFrame:
    """Randomly sample absence (non-landslide) points outside a buffer
    around presence points, restricted to valid raster pixels.

    Args:
        presence_gdf: presence points (already in target CRS).
        valid_mask: boolean (H, W) mask of valid pixels (True = valid).
        transform: affine transform of the raster grid.
        crs: target CRS for the output GeoDataFrame.
        buffer_m: exclusion radius around presence points (in CRS units).
        n: number of absence points (defaults to len(presence_gdf) for 1:1 ratio).
        seed: RNG seed.
    """
    if n is None:
        n = len(presence_gdf)

    rng = np.random.default_rng(seed)
    candidates = _pixel_centers(valid_mask, transform)
    if len(candidates) == 0:
        raise ValueError("No valid pixels available for absence sampling.")

    # Buffer presence points and exclude any candidate pixel that falls inside.
    presence_union = presence_gdf.buffer(buffer_m).unary_union
    cand_gdf = gpd.GeoDataFrame(
        geometry=[Point(xy_) for xy_ in candidates], crs=crs
    )
    outside = ~cand_gdf.intersects(presence_union)
    eligible = cand_gdf[outside].reset_index(drop=True)
    if len(eligible) < n:
        raise ValueError(
            f"Only {len(eligible)} eligible absence pixels but need {n}. "
            "Reduce buffer_m or n."
        )

    idx = rng.choice(len(eligible), size=n, replace=False)
    absence = eligible.iloc[idx].copy().reset_index(drop=True)
    return absence


def build_sample_gdf(
    presence_gdf: gpd.GeoDataFrame, absence_gdf: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Stack presence (label=1) and absence (label=0) into a single GeoDataFrame."""
    pres = gpd.GeoDataFrame(
        {"label": np.ones(len(presence_gdf), dtype=int)},
        geometry=presence_gdf.geometry.values,
        crs=presence_gdf.crs,
    )
    absn = gpd.GeoDataFrame(
        {"label": np.zeros(len(absence_gdf), dtype=int)},
        geometry=absence_gdf.geometry.values,
        crs=absence_gdf.crs,
    )
    samples = pd.concat([pres, absn], ignore_index=True)
    return gpd.GeoDataFrame(samples, geometry="geometry", crs=presence_gdf.crs)
