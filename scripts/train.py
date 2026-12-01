"""Retrain the submitted model: 5-fold CatBoost on dataset/train.csv.

    python scripts/train.py            # writes models/, outputs/ and submissions/

Reproduces notebooks/03_Model_Proper.ipynb (the final competition submission),
and additionally saves the five fold models so they can be reused for inference.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import KFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from gridlock.features import (CAT_FEATURES, FEATURES, add_base_features,  # noqa: E402
                               apply_temperature_imputer, fill_categoricals,
                               fit_temperature_imputer, to_model_frame)

SEED = 42
N_SPLITS = 5


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=str(ROOT / "dataset"))
    ap.add_argument("--model-dir", default=str(ROOT / "models"))
    ap.add_argument("--out-dir", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    data_dir, model_dir, out_dir = Path(args.data_dir), Path(args.model_dir), Path(args.out_dir)
    model_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    train_df = pd.read_csv(data_dir / "train.csv")
    test_df = pd.read_csv(data_dir / "test.csv")
    print(f"train {train_df.shape}, test {test_df.shape}")

    train = add_base_features(train_df)
    train, stats = fit_temperature_imputer(train)
    train = fill_categoricals(train)
    test = apply_temperature_imputer(add_base_features(test_df), stats)
    test = fill_categoricals(test)

    X, X_test = to_model_frame(train), to_model_frame(test)
    y = train["demand"].values

    kf = KFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = np.zeros(len(X))
    test_pred = np.zeros(len(X_test))
    fold_r2 = []
    for fold, (tr_idx, va_idx) in enumerate(kf.split(X), start=1):
        model = CatBoostRegressor(
            iterations=900, learning_rate=0.04, depth=8, cat_features=CAT_FEATURES,
            eval_metric="R2", early_stopping_rounds=100, verbose=0, random_state=SEED,
        )
        model.fit(X.iloc[tr_idx], y[tr_idx], eval_set=(X.iloc[va_idx], y[va_idx]))
        oof[va_idx] = model.predict(X.iloc[va_idx])
        test_pred += model.predict(X_test) / N_SPLITS
        r2 = r2_score(y[va_idx], oof[va_idx])
        fold_r2.append(r2)
        model.save_model(str(model_dir / f"catboost_fold{fold}.cbm"))
        print(f"fold {fold}: R2={r2:.5f}  best_iter={model.get_best_iteration()}  ({time.time()-t0:.0f}s)")

    overall_r2 = r2_score(y, oof)
    metrics = {
        "model": "CatBoostRegressor x5 (KFold, shuffle, seed 42), mean of folds, clipped to [0, 1]",
        "cv_r2": round(float(overall_r2), 5),
        "cv_mae": round(float(mean_absolute_error(y, oof)), 5),
        "fold_r2": [round(float(r), 5) for r in fold_r2],
        "competition_score": round(max(0.0, 100 * overall_r2), 2),
        "n_train_rows": int(len(X)),
        "features": FEATURES,
        "cat_features": CAT_FEATURES,
    }
    stats["known_geohashes"] = sorted(train_df["geohash"].unique().tolist())
    (model_dir / "preprocess.json").write_text(json.dumps(stats))
    (model_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))

    np.save(out_dir / "oof_predictions.npy", oof)
    sub = pd.DataFrame({"Index": test_df["Index"], "demand": np.clip(test_pred, 0, 1)})
    sub.to_csv(out_dir / "submission_reproduced.csv", index=False)
    print(json.dumps({k: metrics[k] for k in ("cv_r2", "cv_mae", "competition_score")}))
    print(f"done in {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
