"""Raster I/O — stack loading, alignment validation, GeoTIFF writing."""

from __future__ import annotations

import os
from typing import Tuple, List

import numpy as np
import rasterio


def list_raster_files(folder: str) -> List[str]:
    """Return a sorted list of GeoTIFF paths in `folder`."""
    if not os.path.isdir(folder):
        raise FileNotFoundError(f"Raster folder not found: {folder}")
    files = sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".tif", ".tiff"))
    )
    if not files:
        raise FileNotFoundError(f"No GeoTIFF files in {folder}")
    return files


def load_raster_stack(folder: str) -> Tuple[np.ndarray, dict, List[str]]:
    """Load every GeoTIFF in `folder` into a single (bands, H, W) stack.

    All rasters must share identical CRS, transform, width, and height.

    Returns:
        stack: float32 array, shape (n_bands, H, W). Nodata values become NaN.
        profile: rasterio profile of the first raster (used for output).
        names: list of factor names derived from filenames (without extension).
    """
    paths = list_raster_files(folder)
    arrays = []
    names = []
    ref_profile = None
    for path in paths:
        with rasterio.open(path) as src:
            if ref_profile is None:
                ref_profile = src.profile.copy()
                ref_crs = src.crs
                ref_transform = src.transform
                ref_shape = (src.height, src.width)
            else:
                if src.crs != ref_crs:
                    raise ValueError(
                        f"CRS mismatch in {path}: {src.crs} vs reference {ref_crs}"
                    )
                if src.transform != ref_transform:
                    raise ValueError(f"Transform mismatch in {path}")
                if (src.height, src.width) != ref_shape:
                    raise ValueError(f"Shape mismatch in {path}")
            arr = src.read(1).astype("float32")
            nodata = src.nodata
            if nodata is not None:
                arr = np.where(arr == nodata, np.nan, arr)
            arrays.append(arr)
            names.append(os.path.splitext(os.path.basename(path))[0])
    stack = np.stack(arrays, axis=0)
    ref_profile.update(count=1, dtype="float32", nodata=np.float32(np.nan))
    return stack, ref_profile, names


def mask_nodata(stack: np.ndarray) -> np.ndarray:
    """Boolean mask of pixels valid across every band (True = valid)."""
    return ~np.any(np.isnan(stack), axis=0)


def write_geotiff(
    array: np.ndarray, profile: dict, path: str, dtype: str = "float32"
) -> None:
    """Write a single-band array to GeoTIFF, preserving CRS/transform."""
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    out_profile = profile.copy()
    out_profile.update(count=1, dtype=dtype)
    with rasterio.open(path, "w", **out_profile) as dst:
        dst.write(array.astype(dtype), 1)
