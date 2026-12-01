# Gridlock: Traffic-Demand Forecasting for Bengaluru

**Flipkart GRiD *Gridlock* Hackathon · Team Curlyhairbaddie (Kriti Kumari, IIT Roorkee)**

A CatBoost model that predicts normalised traffic demand for a road segment (a geohash-6 cell) in a
15-minute time slot, from road context (road type, lanes, large-vehicle access, landmarks) and
weather.

| | |
|---|---|
| **Live demo** | [huggingface.co/spaces/kritik2430/gridlock-traffic-demand](https://huggingface.co/spaces/kritik2430/gridlock-traffic-demand) |
| **Model weights** | [huggingface.co/kritik2430/gridlock-traffic-demand](https://huggingface.co/kritik2430/gridlock-traffic-demand) |
| **Cross-validated R²** | **0.943** (5-fold, 77,299 segment-slots; competition score 94.31) |
| **Cross-validated MAE** | 0.022 on a 0–1 demand scale |

![Predicted vs actual demand](docs/figures/model_pred_vs_actual.png)

---

## Contents
1. [The problem](#the-problem)
2. [Approach](#approach)
3. [Results](#results)
4. [Use the model](#use-the-model)
5. [Reproduce the submission](#reproduce-the-submission)
6. [Repository structure](#repository-structure)
7. [Data exploration](#data-exploration)

## The problem
Bengaluru is one of the world's most congested cities. Gridlock 2.0 asked teams to build a
deployable traffic-demand model from CCTV-derived demand and road-context data. Each row is one
road segment (geohash-6) in one 15-minute slot; the target `demand` is normalised to 0–1.

## Approach
The final model is [`notebooks/03_Model_Proper.ipynb`](notebooks/03_Model_Proper.ipynb), packaged as
the `gridlock` library in [`src/gridlock`](src/gridlock).

**Features**
- **Time:** `timestamp` is split into hour, minute and a 0–95 slot index, each also encoded as
  sine/cosine because traffic is periodic (23:45 is next to 00:00).
- **Location:** the geohash is decoded to coordinates, and its 4- and 5-character prefixes are
  used as regional groupings.
- **Road context:** road type, number of lanes, large-vehicle access, landmarks, temperature and weather.

**Missing values**
- Temperature (3.2 % missing) is filled with the median of its (geohash-4, day) group, falling back
  to the global median.
- Road type and weather are filled with their training modes (Residential, Sunny).

**Model:** a 5-fold CatBoost regressor (depth 8, 900 iterations, learning rate 0.04). CatBoost's
ordered target statistics learn the location × time-slot effect from the categorical columns
without target leakage. The prediction is the mean of the five fold models, clipped to [0, 1].

During development, LightGBM, XGBoost, extra trees, random forest and ridge baselines were
compared in [`notebooks/02_Model_Training.ipynb`](notebooks/02_Model_Training.ipynb). Their CV R² ranged
from 0.87 (ridge) to 0.95 (extra trees). The submitted CatBoost setup relies on CatBoost's
ordered target statistics instead of hand-built, target-encoded history features.

## Results

| Fold | 1 | 2 | 3 | 4 | 5 | **Overall (out-of-fold)** |
|---|---|---|---|---|---|---|
| R² | 0.9434 | 0.9440 | 0.9438 | 0.9402 | 0.9440 | **0.9431** |

The model follows the daily rhythm closely:

![Daily profile](docs/figures/model_daily_profile.png)

Location and time slot dominate; temperature carries more signal than the weather category:

![Feature importance](docs/figures/model_feature_importance.png)

![Demand and error by road type](docs/figures/model_error_by_roadtype.png)

![Spatial demand](docs/figures/spatial_demand_map.png)

*Mean demand per road segment. The challenge data's geohashes are anonymised (they decode to
coordinates that are not Bengaluru's), so the map shows the relative layout only.*

## Use the model

```bash
git clone https://github.com/kriti1730-30/flipkart-gridlock-traffic-demand
cd flipkart-gridlock-traffic-demand
pip install -r requirements.txt
```

```python
import sys; sys.path.insert(0, "src")
from gridlock import TrafficDemandModel

model = TrafficDemandModel.from_hub()           # downloads the 5 fold models (~260 MB) once
model.predict_one(geohash="qp02z9", timestamp="8:30", number_of_lanes=4,
                  large_vehicles="Allowed", landmarks="Yes",
                  road_type="Highway", temperature=24.5, weather="Sunny")
model.daily_profile("qp02z9", 4, "Allowed", "Yes", road_type="Highway")   # 96 slots

import pandas as pd
model.predict(pd.read_csv("examples/sample_input.csv"))   # rows shaped like test.csv
```

Command line and demo:

```bash
python scripts/download_model.py          # optional: cache the weights in models/
python scripts/predict.py --input examples/sample_input.csv --output predictions.csv
python app.py                             # the Gradio demo, locally
```

Inputs: `geohash`, `timestamp` (`H:M`, e.g. `8:30`, `13:0`), `NumberofLanes`, `LargeVehicles`
(`Allowed` / `Not Allowed`), `Landmarks` (`Yes` / `No`); optional `day`, `RoadType`, `Temperature`,
`Weather` (imputed when missing). Geohashes that were not in the training data still get a
prediction, but location effects are then extrapolated from the prefixes and coordinates.

## Reproduce the submission
The challenge data is not redistributed. Put `train.csv` and `test.csv` in [`dataset/`](dataset), then:

```bash
python scripts/train.py          # ~12 min on a laptop CPU; writes models/, outputs/
python scripts/make_figures.py   # regenerates docs/figures/model_*.png
```

`outputs/submission_reproduced.csv` is identical to the submitted
[`submissions/submission_proper.csv`](submissions/submission_proper.csv) on all 41,778 rows
(max absolute difference 0.0).

## Repository structure
```
├── app.py                        Gradio demo (also the Hugging Face Space)
├── src/gridlock/                 features.py (feature pipeline) · model.py (TrafficDemandModel)
├── scripts/                      train.py · predict.py · download_model.py · make_figures.py
├── notebooks/                    01_EDA_Analysis · 02_Model_Training · 03_Model_Proper (submitted)
├── models/                       preprocess.json, metrics.json (weights: Hugging Face Hub)
├── submissions/                  submission_proper.csv (submitted predictions)
├── examples/sample_input.csv
├── docs/solution_writeup.md      the team's write-up
└── docs/figures/                 EDA and model figures
```

## Data exploration
From [`notebooks/01_EDA_Analysis.ipynb`](notebooks/01_EDA_Analysis.ipynb):

| | |
|---|---|
| ![](docs/figures/demand_distribution.png) | ![](docs/figures/demand_log_distribution.png) |
| ![](docs/figures/hourly_demand.png) | ![](docs/figures/demand_roadtype_violin.png) |
| ![](docs/figures/roadtype_analysis.png) | ![](docs/figures/lanes_analysis.png) |
| ![](docs/figures/interaction_roadtype_hour.png) | ![](docs/figures/demand_temp_hexbin.png) |
| ![](docs/figures/missing_percentage.png) | ![](docs/figures/correlation_matrix.png) |

Demand rises sharply from residential roads to streets to highways (mean ≈ 0.06, 0.27 and 0.61),
and 4–5-lane roads carry far more demand than 1–3-lane roads, though they are less common.

## License
MIT. See [LICENSE](LICENSE).
