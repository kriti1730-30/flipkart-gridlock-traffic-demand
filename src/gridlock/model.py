"""Load the trained Gridlock model and predict traffic demand."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from catboost import CatBoostRegressor

from .features import prepare_inference_frame

HUB_REPO_ID = "kritik2430/gridlock-traffic-demand"


class TrafficDemandModel:
    """Five-fold CatBoost ensemble; predictions are the fold average clipped to [0, 1]."""

    def __init__(self, models: list[CatBoostRegressor], stats: dict, meta: dict | None = None):
        self.models = models
        self.stats = stats
        self.meta = meta or {}

    # ------------------------------------------------------------------ loading
    @classmethod
    def load(cls, model_dir: str | Path = "models") -> "TrafficDemandModel":
        model_dir = Path(model_dir)
        stats = json.loads((model_dir / "preprocess.json").read_text())
        meta_path = model_dir / "metrics.json"
        meta = json.loads(meta_path.read_text()) if meta_path.exists() else {}
        models = []
        for path in sorted(model_dir.glob("catboost_fold*.cbm")):
            m = CatBoostRegressor()
            m.load_model(str(path))
            models.append(m)
        if not models:
            raise FileNotFoundError(f"No catboost_fold*.cbm files in {model_dir}")
        return cls(models, stats, meta)

    @classmethod
    def from_hub(cls, repo_id: str = HUB_REPO_ID, revision: str | None = None) -> "TrafficDemandModel":
        """Download the published weights from the Hugging Face Hub and load them."""
        from huggingface_hub import snapshot_download

        path = snapshot_download(repo_id=repo_id, revision=revision,
                                 allow_patterns=["*.cbm", "*.json"])
        return cls.load(path)

    # --------------------------------------------------------------- inference
    @property
    def known_geohashes(self) -> list[str]:
        return self.stats.get("known_geohashes", [])

    def predict(self, raw: pd.DataFrame) -> np.ndarray:
        """Predict demand for rows shaped like test.csv.

        Required columns: geohash, timestamp ("H:M"), NumberofLanes,
        LargeVehicles ("Allowed"/"Not Allowed"), Landmarks ("Yes"/"No").
        Optional: day, RoadType, Temperature, Weather (imputed when missing).
        """
        X = prepare_inference_frame(raw, self.stats)
        preds = np.mean([m.predict(X) for m in self.models], axis=0)
        return np.clip(preds, 0.0, 1.0)

    def predict_one(self, geohash: str, timestamp: str, number_of_lanes: int,
                    large_vehicles: str, landmarks: str, road_type: str | None = None,
                    temperature: float | None = None, weather: str | None = None,
                    day: int | None = None) -> float:
        row = {
            "geohash": geohash, "timestamp": timestamp, "NumberofLanes": number_of_lanes,
            "LargeVehicles": large_vehicles, "Landmarks": landmarks, "RoadType": road_type,
            "Temperature": temperature, "Weather": weather,
        }
        if day is not None:
            row["day"] = day
        return float(self.predict(pd.DataFrame([row]))[0])

    def daily_profile(self, geohash: str, number_of_lanes: int, large_vehicles: str,
                      landmarks: str, road_type: str | None = None,
                      temperature: float | None = None, weather: str | None = None) -> pd.DataFrame:
        """Predicted demand for all 96 fifteen-minute slots of a day at one location."""
        slots = [f"{h}:{m}" for h in range(24) for m in (0, 15, 30, 45)]
        df = pd.DataFrame({
            "geohash": geohash, "timestamp": slots, "NumberofLanes": number_of_lanes,
            "LargeVehicles": large_vehicles, "Landmarks": landmarks, "RoadType": road_type,
            "Temperature": temperature, "Weather": weather,
        })
        df["demand"] = self.predict(df)
        df["time"] = [f"{h:02d}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
        return df[["time", "demand"]]
