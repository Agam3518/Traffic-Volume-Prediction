# Traffic Volume Prediction Using Machine Learning

Predicting the **hourly traffic volume** on the westbound I-94 interstate highway (Minneapolis–St Paul, USA) from time, holiday and weather data, using supervised **regression** models in Python and scikit-learn.

**Best model: Random Forest Regressor — R² = 0.9509, MAE = 250.71, RMSE = 439.64 vehicles/hour**

> Capstone project · Applied Machine Learning · UPES, Dehradun

---

## Team

| Name | SAP ID |
|---|---|
| Bhuvika Nagpal | 590023753 |
| Agam Preet Kaur | 590022030 |
| Hitanshi | 590025821 |
| Sharman Dave | 590026781 |

---

## Problem Statement

Traffic congestion wastes fuel, increases travel time and causes pollution. If traffic authorities can predict how many vehicles will use a highway in a given hour, they can time signals, plan road maintenance and warn commuters in advance.

**Goal:** given the date, hour, holiday status and weather, predict the number of vehicles per hour (`traffic_volume`). Because the target is a continuous number, this is a **regression** problem.

### Objectives

1. Explore the data to find the main traffic patterns (EDA).
2. Clean the data: missing values, duplicates and sensor outliers.
3. Engineer and encode features.
4. Train and compare Linear Regression, Decision Tree Regressor and Random Forest Regressor.
5. Evaluate with MAE, MSE, RMSE and R², and use the best model for live predictions.

---

## Dataset

**Metro Interstate Traffic Volume** — Hogue, J. (2019), UCI Machine Learning Repository
<https://archive.ics.uci.edu/ml/datasets/metro+interstate+traffic+volume>

- 48,204 hourly records, Oct 2012 – Sep 2018
- 9 columns: `holiday`, `temp` (Kelvin), `rain_1h`, `snow_1h`, `clouds_all`, `weather_main`, `weather_description`, `date_time`, `traffic_volume` (target)
- The CSV file is included in this repository.

---

## Repository Structure

```
traffic-volume-prediction/
├── README.md                              # Project overview (this file)
├── Traffic_Volume_Prediction.ipynb        # Complete code with outputs
├── Metro_Interstate_Traffic_Volume.csv    # Dataset
├── requirements.txt                       # Python libraries needed
├── images/                                # Graphs produced by the notebook
│   ├── 01_traffic_distribution.png
│   ├── 02_hourly_traffic.png
│   ├── 03_weather_traffic.png
│   ├── 04_correlation_heatmap.png
│   ├── 05_model_comparison.png
│   ├── 06_actual_vs_predicted.png
│   └── 07_feature_importance.png
└── docs/
    ├── Project_Report.pdf                 # Full project report
    └── Presentation_Slides.pdf            # Presentation slides
```

---

## How to Run

1. Download or clone this repository.
2. Install Python 3 and the required libraries:
   ```bash
   pip install -r requirements.txt
   ```
3. Open `Traffic_Volume_Prediction.ipynb` in **Jupyter Notebook** or **VS Code** (keep the CSV in the same folder).
4. Click **Run All**. All tables, metrics and graphs are generated automatically.

---

## Methodology

1. **Load data** with pandas (`keep_default_na=False` so the text "None" in `holiday` is not read as missing).
2. **Feature engineering:** extract `hour`, `day_of_week`, `month` and `is_weekend` from `date_time`.
3. **EDA:** traffic distribution, hourly pattern (weekday vs weekend), weather effect.
4. **Cleaning:** 0 missing values; removed 17 duplicates, 10 temperature errors (0 K) and 1 rainfall error (9,831 mm) → **48,176 rows**. Converted Kelvin to Celsius.
5. **Preprocessing:** correlation heatmap; `is_holiday` flag; One-Hot Encoding of `weather_main` (`drop_first=True`) → **19 features**.
6. **Split:** 80% train (38,540 rows) / 20% test (9,636 rows), `random_state=42`.
7. **Scaling:** `StandardScaler` (fitted on training data only) for Linear Regression.
8. **Models:** Linear Regression, Decision Tree Regressor (`max_depth=12`), Random Forest Regressor (`n_estimators=100`, `max_depth=15`).
9. **Evaluation:** MAE, MSE, RMSE, R² on the test set.

---

## Results

| Rank | Model | MAE | MSE | RMSE | R² |
|---|---|---|---|---|---|
| 1 | **Random Forest Regressor** | **250.71** | **193,279.51** | **439.64** | **0.9509** |
| 2 | Decision Tree Regressor | 276.58 | 244,975.00 | 494.95 | 0.9378 |
| 3 | Linear Regression | 1,573.02 | 3,226,195.78 | 1,796.16 | 0.1809 |

- Random Forest explains **95%** of the variation in hourly traffic, with an average error of about 251 vehicles (≈8% of mean traffic).
- Linear Regression fails (R² = 0.18) because traffic follows a non-linear daily cycle with two rush-hour peaks.
- Train R² 0.9786 vs test R² 0.9509 for Random Forest: little overfitting.

### Key graphs

**Average traffic by hour — weekday vs weekend**

![Hourly traffic](images/02_hourly_traffic.png)

**Model comparison — R² and RMSE**

![Model comparison](images/05_model_comparison.png)

**Actual vs predicted (Random Forest)**

![Actual vs predicted](images/06_actual_vs_predicted.png)

**Feature importance (Random Forest)**

![Feature importance](images/07_feature_importance.png)

The hour of the day accounts for **84%** of the model's predictive power; day of week and weekend add about 11%; weather contributes less than 4%.

### Live predictions

| Scenario | Predicted vehicles/hour |
|---|---|
| Monday, 8 AM, clear, 15 °C | 5,766 |
| Monday, 3 AM, clear, 10 °C | 339 |
| Sunday, 8 AM, rain 5 mm, 12 °C | 2,122 |

---

## Conclusion

Random Forest Regressor is the best model for this problem (R² = 0.9509). Tree-based models clearly outperform Linear Regression because traffic patterns are non-linear. Time of day is by far the most important factor, while weather has only a small effect.

## Limitations

- Data from a single sensor on one highway.
- No information on accidents, road works or events.
- Random train-test split mixes past and future hours.
- Holidays are marked only on the midnight hour in the raw data.

## Future Scope

- Add lag features (traffic in the previous hour).
- Use a time-based train-test split.
- Hyperparameter tuning and boosting models (e.g. XGBoost).
- Deploy as a Streamlit web app.

---

## Tools Used

Python · pandas · NumPy · Matplotlib · Seaborn · scikit-learn · Jupyter Notebook

## References

1. Hogue, J. (2019). *Metro Interstate Traffic Volume* [Dataset]. UCI Machine Learning Repository.
2. Pedregosa, F. et al. (2011). Scikit-learn: Machine Learning in Python. *JMLR*, 12, 2825–2830.
3. Breiman, L. (2001). Random Forests. *Machine Learning*, 45(1), 5–32.
