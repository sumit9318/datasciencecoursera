"""Feature extraction, encoding, scaling, and train/test split."""

from __future__ import annotations

from typing import Iterable, List, Tuple

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio.transform import rowcol
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def extract_values(
    samples_gdf: gpd.GeoDataFrame,
    stack: np.ndarray,
    profile: dict,
    names: List[str],
) -> pd.DataFrame:
    """Sample raster stack values at every point in `samples_gdf`.

    Returns a DataFrame with one column per factor plus a `label` column.
    Rows with any NaN value (nodata) are dropped.
    """
    transform = profile["transform"]
    h, w = stack.shape[1], stack.shape[2]

    xs = samples_gdf.geometry.x.to_numpy()
    ys = samples_gdf.geometry.y.to_numpy()
    rows, cols = rowcol(transform, xs, ys)
    rows = np.asarray(rows)
    cols = np.asarray(cols)

    in_bounds = (rows >= 0) & (rows < h) & (cols >= 0) & (cols < w)
    rows, cols = rows[in_bounds], cols[in_bounds]
    labels = samples_gdf["label"].to_numpy()[in_bounds]

    data = {name: stack[i, rows, cols] for i, name in enumerate(names)}
    df = pd.DataFrame(data)
    df["label"] = labels
    df = df.dropna().reset_index(drop=True)
    return df


def encode_and_scale(
    df: pd.DataFrame,
    categorical_cols: Iterable[str],
    numeric_cols: Iterable[str],
) -> Tuple[np.ndarray, ColumnTransformer, List[str]]:
    """One-hot encode categoricals and standardize numerics.

    Returns:
        X: design matrix (np.ndarray, float64).
        transformer: fitted ColumnTransformer (re-used for full-raster prediction).
        feature_names: column names of X.
    """
    categorical_cols = list(categorical_cols)
    numeric_cols = list(numeric_cols)

    transformers = []
    if numeric_cols:
        transformers.append(("num", StandardScaler(), numeric_cols))
    if categorical_cols:
        # sklearn>=1.2 uses sparse_output instead of sparse
        try:
            ohe = OneHotEncoder(drop="first", sparse_output=False, handle_unknown="ignore")
        except TypeError:  # pragma: no cover — older sklearn
            ohe = OneHotEncoder(drop="first", sparse=False, handle_unknown="ignore")
        transformers.append(("cat", ohe, categorical_cols))

    transformer = ColumnTransformer(transformers, remainder="drop")
    X = transformer.fit_transform(df[numeric_cols + categorical_cols])

    feature_names: List[str] = list(numeric_cols)
    if categorical_cols:
        ohe = transformer.named_transformers_["cat"]
        feature_names += list(ohe.get_feature_names_out(categorical_cols))
    return X.astype(np.float64), transformer, feature_names


def train_test_split_strat(
    X: np.ndarray, y: np.ndarray, test_size: float = 0.25, seed: int = 42
):
    """Stratified train/test split."""
    return train_test_split(
        X, y, test_size=test_size, random_state=seed, stratify=y
    )
