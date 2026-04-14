"""Classify continuous susceptibility probabilities into discrete classes."""

from __future__ import annotations

import numpy as np


CLASS_LABELS = ["Very Low", "Low", "Moderate", "High", "Very High"]


def classify_susceptibility(
    prob: np.ndarray,
    method: str = "quantile",
    n_classes: int = 5,
    nodata_value: float = -1.0,
) -> np.ndarray:
    """Convert a probability surface into integer class codes (1..n_classes).

    Args:
        prob: (H, W) probability array, with `nodata_value` for invalid pixels.
        method: 'quantile' (numpy quantiles) or 'jenks' (requires mapclassify).
        n_classes: number of susceptibility classes.
        nodata_value: sentinel marking invalid pixels in `prob`.

    Returns:
        (H, W) int16 array with class codes 1..n_classes; invalid pixels = 0.
    """
    valid = prob != nodata_value
    valid_vals = prob[valid]
    if valid_vals.size == 0:
        return np.zeros_like(prob, dtype=np.int16)

    if method == "jenks":
        try:
            import mapclassify  # type: ignore

            jnb = mapclassify.NaturalBreaks(valid_vals, k=n_classes)
            edges = np.concatenate([[valid_vals.min()], jnb.bins])
        except Exception:
            method = "quantile"

    if method == "quantile":
        qs = np.linspace(0, 1, n_classes + 1)
        edges = np.quantile(valid_vals, qs)

    # Ensure unique, monotonically increasing edges (avoid duplicate quantiles).
    edges = np.unique(edges)
    if len(edges) < 2:
        edges = np.array([valid_vals.min(), valid_vals.max() + 1e-9])

    classes = np.zeros_like(prob, dtype=np.int16)
    # np.digitize returns 1..len(edges) for in-range values.
    bins = np.digitize(prob[valid], edges[1:-1], right=False) + 1
    bins = np.clip(bins, 1, n_classes)
    classes[valid] = bins.astype(np.int16)
    return classes
