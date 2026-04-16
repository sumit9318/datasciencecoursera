"""Pixel-wise prediction across the full raster stack → susceptibility GeoTIFF."""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression

from .io_raster import write_geotiff


def predict_surface(
    model: LogisticRegression,
    transformer: ColumnTransformer,
    stack: np.ndarray,
    names: List[str],
    valid_mask: np.ndarray,
    nodata_value: float = -1.0,
) -> np.ndarray:
    """Apply the trained model to every valid pixel in the raster stack.

    Returns a (H, W) array of predicted landslide probabilities. Invalid
    pixels are filled with `nodata_value` (default -1).
    """
    n_bands, h, w = stack.shape
    flat = stack.reshape(n_bands, -1).T  # (H*W, n_bands)
    valid_flat = valid_mask.reshape(-1)

    probs = np.full(h * w, nodata_value, dtype=np.float32)
    if not valid_flat.any():
        return probs.reshape(h, w)

    df = pd.DataFrame(flat[valid_flat], columns=names)
    X = transformer.transform(df)
    probs[valid_flat] = model.predict_proba(X)[:, 1].astype(np.float32)
    return probs.reshape(h, w)


def write_susceptibility(
    prob: np.ndarray, profile: dict, out_path: str, nodata_value: float = -1.0
) -> None:
    """Write the susceptibility surface to a GeoTIFF."""
    out_profile = profile.copy()
    out_profile.update(count=1, dtype="float32", nodata=nodata_value)
    write_geotiff(prob, out_profile, out_path, dtype="float32")
