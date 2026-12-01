"""Model-result figures for the README (run after scripts/train.py).

    python scripts/make_figures.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from catboost import CatBoostRegressor  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from gridlock.features import add_base_features, FEATURES  # noqa: E402

FIG = ROOT / "docs" / "figures"
FIG.mkdir(parents=True, exist_ok=True)

SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3de"
BLUE, ORANGE, AQUA, GRAY = "#2a78d6", "#eb6834", "#1baf7a", "#a3a29c"
SEQ = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 10,
    "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left",
})


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIG / name, dpi=150)
    plt.close(fig)
    print("wrote", name)


def main():
    train = pd.read_csv(ROOT / "dataset" / "train.csv")
    oof = np.load(ROOT / "outputs" / "oof_predictions.npy")
    metrics = json.loads((ROOT / "models" / "metrics.json").read_text())
    df = add_base_features(train)
    df["pred"] = np.clip(oof, 0, 1)

    # 1. Predicted vs actual (out-of-fold)
    fig, ax = plt.subplots(figsize=(6.2, 5.4))
    hb = ax.hexbin(df["demand"], df["pred"], gridsize=60, bins="log", mincnt=1,
                   cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ))
    ax.plot([0, 1], [0, 1], color=INK2, lw=1, ls="--")
    ax.text(0.97, 0.92, "perfect prediction", color=INK2, ha="right", fontsize=9, rotation=0)
    ax.set_xlabel("Actual demand")
    ax.set_ylabel("Predicted demand (out-of-fold)")
    ax.set_title(f"Out-of-fold predictions, 5-fold CV  (R² = {metrics['cv_r2']:.3f})")
    cb = fig.colorbar(hb, ax=ax, shrink=0.8)
    cb.set_label("rows per cell (log)", color=INK2)
    cb.outline.set_visible(False)
    save(fig, "model_pred_vs_actual.png")

    # 2. Daily profile: actual vs predicted mean demand per 15-minute slot
    prof = df.groupby("time_slot")[["demand", "pred"]].mean()
    hours = prof.index / 4
    fig, ax = plt.subplots(figsize=(8.5, 4))
    ax.plot(hours, prof["demand"], color=BLUE, lw=2, label="Actual")
    ax.plot(hours, prof["pred"], color=ORANGE, lw=2, ls="--", label="Predicted (out-of-fold)")
    ax.set_xticks(range(0, 25, 3))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(0, 25, 3)])
    ax.set_xlim(0, 24)
    ax.set_ylabel("Mean demand")
    ax.set_title("Average demand through the day, actual vs predicted")
    ax.legend(frameon=False, loc="upper left")
    save(fig, "model_daily_profile.png")

    # 3. Spatial map: mean demand per geohash cell
    geo = df.groupby("geohash").agg(lat=("lat", "first"), lon=("lon", "first"),
                                    demand=("demand", "mean"), n=("demand", "size")).reset_index()
    fig, ax = plt.subplots(figsize=(7, 6))
    sc = ax.scatter(geo["lon"], geo["lat"], c=geo["demand"], s=18, marker="s", linewidths=0,
                    cmap=matplotlib.colors.LinearSegmentedColormap.from_list("seq", SEQ),
                    norm=matplotlib.colors.PowerNorm(0.5))
    ax.set_xlabel("Decoded longitude (anonymised geohash grid)")
    ax.set_ylabel("Decoded latitude (anonymised geohash grid)")
    ax.set_title(f"Mean demand per road segment ({len(geo):,} geohash-6 cells)")
    ax.set_aspect("equal", adjustable="datalim")
    cb = fig.colorbar(sc, ax=ax, shrink=0.8)
    cb.set_label("mean demand", color=INK2)
    cb.outline.set_visible(False)
    save(fig, "spatial_demand_map.png")

    # 4. Feature importance from the trained fold models (mean across folds)
    imps = []
    for p in sorted((ROOT / "models").glob("catboost_fold*.cbm")):
        m = CatBoostRegressor()
        m.load_model(str(p))
        imps.append(pd.Series(m.get_feature_importance(), index=m.feature_names_))
    imp = pd.concat(imps, axis=1).mean(axis=1).reindex(FEATURES).sort_values()
    fig, ax = plt.subplots(figsize=(7, 5.6))
    ax.barh(imp.index, imp.values, color=BLUE, height=0.65)
    for y, v in enumerate(imp.values):
        ax.text(v + imp.max() * 0.01, y, f"{v:.1f}", va="center", fontsize=8, color=INK2)
    ax.set_xlabel("CatBoost feature importance (mean of 5 folds)")
    ax.set_title("What drives the prediction")
    ax.grid(axis="y", visible=False)
    save(fig, "model_feature_importance.png")

    # 5. Residuals by road type
    df["RoadType"] = df["RoadType"].fillna("Residential")
    df["abs_err"] = (df["pred"] - df["demand"]).abs()
    res = df.groupby("RoadType").agg(mae=("abs_err", "mean"), demand=("demand", "mean"), n=("demand", "size"))
    res = res.reindex(["Residential", "Street", "Highway"])
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.4))
    axes[0].bar(res.index, res["demand"], color=BLUE, width=0.55)
    axes[0].set_title("Mean demand by road type")
    axes[1].bar(res.index, res["mae"], color=BLUE, width=0.55)
    axes[1].set_title("Mean absolute error by road type")
    for ax, col in zip(axes, ["demand", "mae"]):
        ax.grid(axis="x", visible=False)
        for x, v in enumerate(res[col]):
            ax.text(x, v, f"{v:.3f}", ha="center", va="bottom", fontsize=9, color=INK2)
    save(fig, "model_error_by_roadtype.png")


if __name__ == "__main__":
    main()
