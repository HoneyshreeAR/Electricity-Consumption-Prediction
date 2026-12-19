# Electricity Consumption Prediction

A small Flask app that predicts electricity use in kilowatt-hours from previous usage, the appliance, and how long it runs.

Live demo: https://electricity-consumption-prediction-bsut.onrender.com

## What it does

You enter previous electricity usage (kWh), choose an appliance, and enter usage time in hours. The app looks up a fixed wattage for that appliance, builds the input features, and returns a predicted consumption in kWh.

The saved model is linear regression. One of its inputs is

`energy = appliance_power * usage_hours / 1000`

which is the usual conversion from watts and hours into kilowatt-hours. Training and the web app use the same column names and order: `previous_usage`, `appliance_power`, `usage_hours`, `energy`.

## Dataset

`electricity.csv` is tab-separated and has **50,000** rows with no missing values. Columns:

| Column | Role |
|---|---|
| `previous_usage` | Earlier consumption, kWh |
| `appliance_power` | Appliance power, watts |
| `usage_hours` | How long it ran |
| `consumption` | Target, kWh |
| `appliance_type` | Label only. The model does not use it |

There are 12 appliance types. The file is split 80% train / 20% test (`random_state=42`), so the scores below are on the same **10,000** held-out rows.

## Results

| Model | MAE (kWh) | RMSE (kWh) | R² | Negative predictions |
|---|---:|---:|---:|---:|
| Linear regression | 1.6537 | 2.2457 | 0.8010 | 1,958 |
| Linear regression + energy | 0.1260 | 0.2553 | 0.9974 | 0 |

## Why the original model failed

The first model added the inputs together:

`kWh ≈ 0.010 × previous_usage + 0.006 × watts + 0.642 × hours − 3.82`

Real energy is a product, not a sum. A 2,400 W appliance run for 12 hours uses about 29 kWh. The same appliance run for a few minutes uses under 1 kWh. The original line still added a large fixed amount for "high watts" either way, so long runs were too low and short runs of powerful appliances were far too high. The negative intercept also pushed low-power appliances (bulbs, fans, laptops) below zero: **1,958** of 10,000 test predictions were negative. Consumption cannot be negative.

Giving the model `energy` lets it learn a coefficient of about **1.0** on watt-hours. Power and hours by themselves then drop to about zero, and no test prediction is negative.

## What changed

- `train_model.py` builds `energy` and saves linear regression with that feature to `model.pkl`.
- `app.py` computes `energy` the same way before predicting, and the Flask server runs with `debug=False`.
- The form and wattage table include four appliance types that were in the dataset but missing from the app.

## Added appliances

These wattages are assumed nameplate values, not values read from each row.

| Appliance | Assumed power |
|---|---:|
| Microwave | 1100 W |
| Desktop Computer | 250 W |
| Electric Iron | 1200 W |
| Water Pump | 750 W |

The other appliances were already in the app: Fan 75 W, Air Conditioner 1500 W, Television 100 W, Refrigerator 180 W, Washing Machine 500 W, LED Bulb 12 W, Laptop 65 W, Water Heater 2000 W.

## How to run

Install the libraries, train (this also overwrites `model.pkl`), then start the app from this folder:

```bash
pip install flask pandas scikit-learn joblib
python train_model.py
python app.py
```

Open http://127.0.0.1:5000. `model.pkl` is already included, so you can skip training and run `python app.py` if you only want the site.

## Limitations

The dataset looks synthetic. On the test set, `appliance_power * usage_hours / 1000` already matches `consumption` with an MAE of about 0.30 kWh and an R² of about 0.99, so the target is almost exactly watt-hours plus a little noise. `previous_usage` has almost no effect: its correlation with consumption is about 0.02, and the saved model only adds about 0.012 kWh per previous kWh. The app also uses one fixed wattage per appliance, while the CSV has a different power on every row.
