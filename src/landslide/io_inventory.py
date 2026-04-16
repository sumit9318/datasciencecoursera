"""Landslide inventory I/O — load shapefile/GeoJSON, reproject, polygon→centroid."""

from __future__ import annotations

import os

import geopandas as gpd


def load_inventory(path: str, target_crs) -> gpd.GeoDataFrame:
    """Load a landslide inventory (point or polygon) and reproject to `target_crs`.

    Polygon geometries are converted to centroids so every record becomes a
    presence point usable for sampling.
    """
    if not os.path.exists(path):
        raise FileNotFoundError(f"Inventory file not found: {path}")
    gdf = gpd.read_file(path)
    if gdf.empty:
        raise ValueError(f"Inventory file is empty: {path}")
    if gdf.crs is None:
        raise ValueError(
            "Inventory has no CRS — please assign one before loading."
        )
    if target_crs is not None and gdf.crs != target_crs:
        gdf = gdf.to_crs(target_crs)
    # Convert polygons / multipolygons / lines to centroids.
    geom_types = set(gdf.geom_type.unique())
    if geom_types - {"Point", "MultiPoint"}:
        gdf = gdf.copy()
        gdf["geometry"] = gdf.geometry.centroid
    return gdf
