"""Gridlock demo: forecast 15-minute traffic demand for a road segment.

Run locally:  python app.py   (uses models/ if the .cbm files are present, else downloads from the Hugging Face Hub)
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))

import gradio as gr  # noqa: E402
import pandas as pd  # noqa: E402

from gridlock import TrafficDemandModel  # noqa: E402
from gridlock.features import ROAD_TYPES, WEATHER_TYPES  # noqa: E402
from gridlock.model import HUB_REPO_ID  # noqa: E402

MODEL_DIR = ROOT / "models"
MODEL = (TrafficDemandModel.load(MODEL_DIR) if any(MODEL_DIR.glob("catboost_fold*.cbm"))
         else TrafficDemandModel.from_hub())
GEOHASHES = MODEL.known_geohashes
SLOTS = [f"{h}:{m:02d}" for h in range(24) for m in (0, 15, 30, 45)]
R2 = MODEL.meta.get("cv_r2", 0.943)


def _ts(slot: str) -> str:
    h, m = slot.split(":")
    return f"{int(h)}:{int(m)}"   # the training data writes times as H:M without padding


def predict(geohash, slot, road, lanes, large, landmarks, temp, weather):
    if not geohash:
        raise gr.Error("Pick a geohash.")
    temp = None if temp in (None, "") else float(temp)
    value = MODEL.predict_one(geohash, _ts(slot), int(lanes), large, landmarks,
                              road_type=road, temperature=temp, weather=weather)
    prof = MODEL.daily_profile(geohash, int(lanes), large, landmarks,
                               road_type=road, temperature=temp, weather=weather)
    prof["hour"] = [i / 4 for i in range(96)]
    peak = prof.loc[prof["demand"].idxmax()]
    known = "" if geohash in GEOHASHES else "  \n_This geohash was not in the training data, so location effects are extrapolated._"
    md = (f"### Predicted demand at {slot}: **{value:.3f}**\n"
          f"Demand is normalised to 0–1 (1 = the busiest observed segment-slot).  \n"
          f"Busiest time for this segment: **{peak['time']}** ({peak['demand']:.3f}){known}")
    return md, prof[["hour", "demand"]]


def score_file(file):
    if file is None:
        raise gr.Error("Upload a CSV shaped like the challenge test.csv.")
    df = pd.read_csv(file.name if hasattr(file, "name") else file)
    need = ["geohash", "timestamp", "NumberofLanes", "LargeVehicles", "Landmarks"]
    missing = [c for c in need if c not in df.columns]
    if missing:
        raise gr.Error(f"Missing columns: {', '.join(missing)}")
    if len(df) > 50000:
        raise gr.Error("Please upload at most 50,000 rows per file.")
    df["demand"] = MODEL.predict(df)
    out = Path(tempfile.mkdtemp()) / "gridlock_predictions.csv"
    df.to_csv(out, index=False)
    return df.head(500), str(out)


with gr.Blocks(title="Gridlock traffic demand", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# Gridlock: traffic-demand forecasting\n"
        "Flipkart GRiD *Gridlock* hackathon (Bengaluru traffic). A 5-fold CatBoost ensemble predicts "
        "normalised traffic demand for a road segment (geohash-6) in a 15-minute slot from road context "
        f"and weather. Cross-validated R² **{R2:.3f}** on 77,299 segment-slots."
    )
    with gr.Tab("Forecast a segment"):
        with gr.Row():
            with gr.Column():
                geohash = gr.Dropdown(GEOHASHES, value=GEOHASHES[0] if GEOHASHES else None,
                                      allow_custom_value=True, label="Road segment (geohash-6)")
                slot = gr.Dropdown(SLOTS, value="9:00", label="Time slot")
                road = gr.Radio(ROAD_TYPES, value="Residential", label="Road type")
                lanes = gr.Slider(1, 5, value=2, step=1, label="Number of lanes")
                large = gr.Radio(["Allowed", "Not Allowed"], value="Not Allowed", label="Large vehicles")
                landmarks = gr.Radio(["Yes", "No"], value="No", label="Landmarks nearby")
                temp = gr.Number(value=None, label="Temperature °C (blank = imputed)")
                weather = gr.Radio(WEATHER_TYPES, value="Sunny", label="Weather")
                go = gr.Button("Predict", variant="primary")
            with gr.Column():
                result = gr.Markdown()
                plot = gr.LinePlot(x="hour", y="demand", label="Predicted demand through the day",
                                   x_title="Hour of day", y_title="Predicted demand", height=320)
        inputs = [geohash, slot, road, lanes, large, landmarks, temp, weather]
        go.click(predict, inputs, [result, plot])
        demo.load(predict, inputs, [result, plot])

    with gr.Tab("Score a CSV"):
        gr.Markdown("Columns: `geohash`, `timestamp` (H:M), `NumberofLanes`, `LargeVehicles`, `Landmarks`; "
                    "optional `day`, `RoadType`, `Temperature`, `Weather` (imputed when missing).")
        upload = gr.File(label="CSV", file_types=[".csv"])
        run = gr.Button("Predict", variant="primary")
        table = gr.Dataframe(label="First 500 predictions", wrap=True)
        download = gr.File(label="Download all predictions")
        run.click(score_file, upload, [table, download])

    with gr.Tab("About"):
        gr.Markdown(
            "**Features:** hour, minute and 15-minute slot (raw and sine/cosine encoded), decoded geohash "
            "coordinates, geohash prefixes (4 and 5 characters), road type, lanes, large-vehicle access, "
            "landmarks, temperature and weather. CatBoost's ordered target statistics learn the "
            "location × time-slot effect without target leakage.\n\n"
            "**Imputation:** temperature from the (geohash-4, day) median, then the global median; "
            "road type → Residential and weather → Sunny (training modes).\n\n"
            "Code: [github.com/kriti1730-30/flipkart-gridlock-traffic-demand]"
            "(https://github.com/kriti1730-30/flipkart-gridlock-traffic-demand) · "
            f"Model: [huggingface.co/{HUB_REPO_ID}](https://huggingface.co/{HUB_REPO_ID})"
        )

if __name__ == "__main__":
    demo.launch()
