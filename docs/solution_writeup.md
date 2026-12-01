# Flipkart GRiD Gridlock Hackathon: solution write-up

**Team Curlyhairbaddie**

Kriti Kumari, IIT Roorkee

## Problem Statement: Traffic Demand Prediction

Bengaluru's gridlock has turned everyday movement into a city-scale productivity leak, wasting millions of hours across commuters, logistics, and emergency response. Gridlock 2.0 is about building a real, deployable traffic-demand model from CCTV and road-context data.

**Goal:** Predict traffic demand/congestion patterns to support smarter mobility decisions, enable us for faster monitoring, and increase operational action.

**Bengaluru Traffic Statistics:**

* Bengaluru is the world's 2nd most congested city.

* The metro area has about 14.4 million people (14M+).

* Commuters lose ~168 hours per year in traffic.

* Average congestion level: 115.2%.

* Average speed (Evening rush hour): 13.2 km/h.

* Average Speed overall: 16.6 km/h.

* Average Trip: 4.2 Km.

* Time taken to travel 10 km: 45 min 27 s.

**Top 10 Most Congested Cities:**

1. Mexico City (76%)

2. Bengaluru (74%)

3. Dublin (73%)

4. Lodz (73%)

5. Pune (71%)

6. Lubin (70%)

7. Bogota (70%)

8. Arequipa (70%)

9. Lima (69%)

10. Bangkok (68%) *(Source: TomTom - Netherlands-based location technology firm / The Hindu)*

---

## Exploratory Data Analysis (EDA)

**Key Insight:** Traffic demand is heavily skewed toward low values, so we used a log1p transformation to stabilize the distribution and make the modeling problem more tractable.

**Core Factors Analyzed:** Number of Lanes, Large Vehicles, Temperature, Landmarks, Timestamp, Road Type, Weather, Geohash.

---

## Handling Missing Values

**Missing Data Percentages:**

* Temperature: 3.23%

* Weather (None): 1.03%

* RoadType: 0.78%

**Imputation Strategies:**

*
**Temperature:** Imputed using the median within each `geo_p4` + day group to preserve local climatic variation; if no group value is available, the global median is used as a fallback.

*
**RoadType:** Missing values are filled as Residential (mode value).

*
**Weather:** Missing values are filled as Sunny (mode value).

---

## Feature Engineering

*
**Interaction Features:** Features like `Road_x_Lanes` and `Road_x_Hour` let the model capture that a highway at 6 PM behaves very differently from a residential road at the same hour.

*
**Missingness Flags:** Flags like `has_missing_roadtype`, `has_missing_temp`, and `has_missing_weather` preserve useful absence signals instead of hiding them.

*
**Time Splitting:** `timestamp` is split into hour, minute, and time_slot so the model can learn intra-day traffic patterns instead of treating time as a raw string.

*
**Cyclical Encodings:** `hour_sin`, `hour_cos`, `slot_sin`, and `slot_cos` are added because traffic is periodic, not linear.

*
**Spatial Location:** `geohash` is decoded into latitude and longitude to expose spatial location directly.

*
**Regional Structure:** Geohash prefixes `geo_p4` and `geo_p5` capture regional structure and help CatBoost learn location-specific demand behavior.

*
**Historical Memory:** Lag-style demand features from data, such as `geo_demand_mean`, `geo_demand_median`, `geo_demand_std`, `geo_demand_max`, `geo_demand_count`, and `geo_time_demand`, inject historical road-level memory.

**RoadType & Lane Insights:**

* Demand rises sharply from Residential -> Street -> Highway.

* Highways have the highest median demand and the largest spread, indicating persistent congestion pressure.

* 4-5 lane roads show much higher demand than 1-3 lane roads even though they are less common.

* Residential roads dominate the data volume, so they matter at scale even when individual demand is lower, but highways dominate congestion intensity.

---

## Model Training: Overview & Key Findings

**The Challenge:** Anticipating traffic flow is highly complex due to the interconnected nature of time, location, and environmental factors. Relying on historical averages leads to inefficient resource allocation.

**The Solution:** We developed an advanced machine-learning engine capable of forecasting traffic demand at granular 15-minute intervals across specific micro-locations.

**Key Performance Metric:**

*
**94.1% Predictive Accuracy (R² Score):** Our CatBoost model successfully explains over 94.1% of the variance in traffic demand, giving us a highly reliable tool for proactive decision-making.

**What Actually Drives Traffic Demand?**

* The combination of a specific micro-location and the exact 15-minute time slot is the single most powerful predictor of demand.

*
**Metric:** Geo-spatial time features completely dominated the model's feature importance ranking over standard attributes.

* **Infrastructure Defines Baseline Volume:** The type of road drastically dictates capacity and expected demand. Highways process massive volume (averaging ~0.61 demand) compared to standard Streets (~0.27) and Residential areas (~0.06).

---

## Key Findings & Impact

**Environmental Nuance over Broad Categories:**

* Granular temperature variations affect traffic behavior far more than broad weather categories (e.g., "Sunny" vs. "Rainy").

* Continuous Temperature data ranked as the #2 most important predictive feature overall, whereas categorical weather labels showed minimal direct impact.

**Advanced Feature Engineering & Architecture:**

1.
**Overcoming High-Cardinality Spatial Data:** Rather than relying on simple coordinates, we utilized Geohash strings and decoded them into prefixes (`geo_p4`, `geo_p5`).

*
**Optimization:** Leveraged CatBoost's native ordered target statistics to perfectly emulate geohash and time-slot target encoding without introducing data leakage.

2. **Capturing Cyclical Seasonality:** Time isn't linear; 23:59 is next to 00:00. We engineered cyclical sine and cosine transformations for both hours and 15-minute time slots (`slot_sin`, `slot_cos`).

3. **Contextual Data Imputation:** Missing temperature values weren't filled with blind global averages. We mapped missing data using localized spatial-temporal group medians (Geohash Prefix + Day), preserving local weather anomalies.

---
