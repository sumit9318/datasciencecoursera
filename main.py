"""End-to-end CLI for logistic regression landslide susceptibility mapping.

Examples
--------
# Run with synthetic demo data (generated on the fly under data/demo/):
python main.py --demo

# Run on real data:
python main.py \
    --rasters /path/to/rasters_folder \
    --inventory /path/to/landslides.shp \
    --categorical lithology,landuse
"""

from __future__ import annotations

import argparse
import os
import sys
from typing import List

# Allow `python main.py` from the repo root to import `landslide`.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import numpy as np  # noqa: E402

from landslide.classify import classify_susceptibility  # noqa: E402
from landslide.features import (  # noqa: E402
    encode_and_scale,
    extract_values,
    train_test_split_strat,
)
from landslide.io_inventory import load_inventory  # noqa: E402
from landslide.io_raster import (  # noqa: E402
    load_raster_stack,
    mask_nodata,
    write_geotiff,
)
from landslide.model_sklearn import (  # noqa: E402
    cross_validate_auc,
    evaluate,
    fit_sklearn,
)
from landslide.model_stats import fit_statsmodels, write_stats_report  # noqa: E402
from landslide.plots import plot_feature_importance, plot_roc  # noqa: E402
from landslide.predict import predict_surface, write_susceptibility  # noqa: E402
from landslide.sampling import build_sample_gdf, generate_absence_points  # noqa: E402
from landslide.synthetic import generate_demo  # noqa: E402


DEFAULT_DEMO_DIR = os.path.join(os.path.dirname(__file__), "data", "demo")
DEFAULT_OUT_DIR = os.path.join(os.path.dirname(__file__), "outputs")
DEFAULT_FIG_DIR = os.path.join(os.path.dirname(__file__), "figures")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Logistic regression landslide susceptibility mapping."
    )
    p.add_argument(
        "--demo",
        action="store_true",
        help="Generate synthetic data and run the full pipeline.",
    )
    p.add_argument("--rasters", help="Folder of conditioning factor GeoTIFFs.")
    p.add_argument("--inventory", help="Path to landslide inventory (shp/geojson).")
    p.add_argument(
        "--categorical",
        default="",
        help="Comma-separated names of categorical raster factors "
        "(matching their filenames without extension). Example: 'lithology,landuse'",
    )
    p.add_argument("--out-dir", default=DEFAULT_OUT_DIR)
    p.add_argument("--fig-dir", default=DEFAULT_FIG_DIR)
    p.add_argument(
        "--buffer",
        type=float,
        default=500.0,
        help="Exclusion buffer (CRS units) around presence points for absence sampling.",
    )
    p.add_argument("--test-size", type=float, default=0.25)
    p.add_argument("--cv-folds", type=int, default=5)
    p.add_argument("--classes", type=int, default=5)
    p.add_argument(
        "--class-method",
        choices=["quantile", "jenks"],
        default="quantile",
    )
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def _resolve_inputs(args: argparse.Namespace) -> tuple[str, str, List[str]]:
    """Return (rasters_dir, inventory_path, categorical_cols)."""
    if args.demo:
        print(f"[demo] Generating synthetic data in {DEFAULT_DEMO_DIR}")
        paths = generate_demo(DEFAULT_DEMO_DIR, seed=args.seed)
        rasters_dir = paths["rasters_dir"]
        inventory_path = paths["inventory_path"]
        categorical = ["lithology", "landuse"]
    else:
        if not args.rasters or not args.inventory:
            raise SystemExit(
                "Error: --rasters and --inventory are required unless --demo is used."
            )
        rasters_dir = args.rasters
        inventory_path = args.inventory
        categorical = (
            [c.strip() for c in args.categorical.split(",") if c.strip()]
            if args.categorical
            else []
        )
    return rasters_dir, inventory_path, categorical


def run(args: argparse.Namespace) -> dict:
    rasters_dir, inventory_path, categorical_cols = _resolve_inputs(args)

    # 1. Load raster stack + nodata mask --------------------------------------
    print(f"[1/9] Loading rasters from {rasters_dir}")
    stack, profile, names = load_raster_stack(rasters_dir)
    valid_mask = mask_nodata(stack)
    print(
        f"      → {len(names)} factors, grid {stack.shape[1]}x{stack.shape[2]}, "
        f"{int(valid_mask.sum())} valid pixels."
    )

    # 2. Load inventory + reproject -------------------------------------------
    print(f"[2/9] Loading landslide inventory from {inventory_path}")
    presence = load_inventory(inventory_path, profile["crs"])
    print(f"      → {len(presence)} presence points (CRS={presence.crs}).")

    # 3. Generate absence points + 4. Build sample GeoDataFrame ---------------
    print(f"[3/9] Sampling absence points (buffer={args.buffer})")
    absence = generate_absence_points(
        presence,
        valid_mask,
        profile["transform"],
        crs=profile["crs"],
        buffer_m=args.buffer,
        seed=args.seed,
    )
    samples = build_sample_gdf(presence, absence)
    print(f"      → {len(samples)} samples ({(samples.label==1).sum()} P / "
          f"{(samples.label==0).sum()} A).")

    # 5. Extract raster values at sample points -------------------------------
    print("[4/9] Extracting raster values at sample points")
    df = extract_values(samples, stack, profile, names)
    print(f"      → feature table shape {df.shape} (after dropping nodata rows).")

    numeric_cols = [c for c in names if c not in categorical_cols]
    print(f"      numeric={numeric_cols}, categorical={categorical_cols}")

    # 6. Encode + scale -------------------------------------------------------
    print("[5/9] Encoding categoricals & standardizing numerics")
    X, transformer, feature_names = encode_and_scale(
        df, categorical_cols=categorical_cols, numeric_cols=numeric_cols
    )
    y = df["label"].to_numpy()

    # 7. Train/test split -----------------------------------------------------
    X_tr, X_te, y_tr, y_te = train_test_split_strat(
        X, y, test_size=args.test_size, seed=args.seed
    )
    print(f"      → train={len(X_tr)}, test={len(X_te)}")

    # 8. statsmodels Logit (inference) ---------------------------------------
    os.makedirs(args.out_dir, exist_ok=True)
    print("[6/9] Fitting statsmodels Logit (inference)")
    sm_results = fit_statsmodels(X_tr, y_tr, feature_names)
    stats_report = os.path.join(args.out_dir, "stats_report.txt")
    write_stats_report(sm_results, stats_report)
    print(f"      → wrote {stats_report} (pseudo-R² = {sm_results.prsquared:.4f})")

    # 9. sklearn LogisticRegression (prediction + CV) -------------------------
    print("[7/9] Fitting scikit-learn LogisticRegression + cross-validation")
    sk_model = fit_sklearn(X_tr, y_tr, seed=args.seed)
    cv_scores = cross_validate_auc(
        sk_model, X, y, k=args.cv_folds, seed=args.seed
    )
    metrics = evaluate(sk_model, X_te, y_te)
    print(
        f"      → test accuracy = {metrics['accuracy']:.3f}, "
        f"test AUC = {metrics['auc']:.3f}, "
        f"CV-AUC = {cv_scores.mean():.3f} ± {cv_scores.std():.3f}"
    )
    print(f"      confusion matrix = {metrics['confusion_matrix']}")

    # 10. Plots ---------------------------------------------------------------
    os.makedirs(args.fig_dir, exist_ok=True)
    roc_path = os.path.join(args.fig_dir, "roc.png")
    fi_path = os.path.join(args.fig_dir, "feature_importance.png")
    plot_roc(metrics["fpr"], metrics["tpr"], metrics["auc"], roc_path)
    plot_feature_importance(sk_model.coef_.ravel(), feature_names, fi_path)
    print(f"[8/9] Saved plots → {roc_path}, {fi_path}")

    # 11. Predict susceptibility surface + classify ---------------------------
    print("[9/9] Predicting susceptibility surface across the study area")
    prob = predict_surface(sk_model, transformer, stack, names, valid_mask)
    susc_path = os.path.join(args.out_dir, "susceptibility.tif")
    write_susceptibility(prob, profile, susc_path)
    print(f"      → wrote {susc_path}")

    classes = classify_susceptibility(
        prob, method=args.class_method, n_classes=args.classes
    )
    classes_profile = profile.copy()
    classes_profile.update(dtype="int16", nodata=0)
    classes_path = os.path.join(args.out_dir, "susceptibility_classes.tif")
    write_geotiff(classes, classes_profile, classes_path, dtype="int16")
    print(f"      → wrote {classes_path}")

    return {
        "susceptibility_path": susc_path,
        "classes_path": classes_path,
        "stats_report": stats_report,
        "auc": metrics["auc"],
        "cv_auc_mean": float(np.mean(cv_scores)),
    }


def main() -> int:
    args = parse_args()
    summary = run(args)
    print("\n=== Done ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
