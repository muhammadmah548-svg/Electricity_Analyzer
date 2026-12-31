# ⚡ Sukkur Electricity Analyzer — Streamlit App

A professional Streamlit web application that analyzes household electricity
consumption in the Sukkur (SEPCO) region of Pakistan using real weather data,
a trained machine-learning model, and the current NEPRA tariff.

> **Pehle ye parh lo:** Urdu + English mein poori explanation ke liye
> [`GUIDE_URDU_ENGLISH.md`](GUIDE_URDU_ENGLISH.md) dekho.
> Is workspace mein **sirf Streamlit wala project** hai — Django is mein nahi hai.

## Quick start

**Windows (easiest):** double-click **`chalao.bat`** — packages install honge
aur app `http://localhost:8501` par khul jayegi.

**Manual:**
```bash
pip install -r requirements.txt
streamlit run app.py
```

Requires Python 3.11–3.13 (see notes in `requirements.txt` for 3.14).

## The six pages

| Page | What it does |
|---|---|
| **Dashboard** | Filters (year, income, feeder, AC), KPIs, seasonality vs temperature, appliance split, browsable dataset. Saved household filter supported. |
| **Household analyzer** | Any of the 200 homes: monthly bills, daily actual-vs-expected, anomaly flags, forecast, **Save to Dashboard** button. Quick demos: SKR-001, SKR-002, SKR-044 (fault demo). |
| **Predict & save** | Describe any home → **Predict bill** → 12-month outlook, line-by-line bill, savings measures with combined saving. |
| **Analyze my bills** | Upload your own daily/monthly CSV; every month is re-priced at the current tariff. |
| **Bill calculator** | Units + load + previous months over 200 → category, total, per-unit cost, the 200-unit cliff warning. |
| **Model performance** | Validation/test/new-household metrics, anomaly precision/recall/F1 (86/90 episodes), feature importance. |

## Professional layout

```
streamlit-workspace/
├── app.py                  # entry point — navigation of the 6 pages
├── chalao.bat / run.sh     # one-click launch (Windows / Mac-Linux)
├── requirements.txt
├── README.md               # this file
├── GUIDE_URDU_ENGLISH.md   # complete bilingual explanation + viva guide
├── .streamlit/config.toml  # professional theme (teal/navy, light)
├── config/tariff.json      # NEPRA tariff rates — single source of truth
├── data/
│   ├── electricity_consumption.csv.gz   # 213,000 daily rows (compressed)
│   ├── households.csv                   # 200 household profiles
│   └── weather_sukkur.csv               # real Open-Meteo Sukkur weather
├── models/
│   ├── model_bundle.joblib              # trained HistGradientBoosting model
│   ├── metrics.json · feature_importance.csv · test_predictions.csv
├── src/                    # reusable engine (no UI code)
│   ├── features.py   # feature pipeline shared by training & prediction
│   ├── tariff.py     # NEPRA bill engine (protected/unprotected, slabs, taxes)
│   ├── analysis.py   # summaries, forecast, anomaly detection
│   ├── savings.py    # savings measures library
│   ├── calendar_pk.py# Pakistan calendar flags (Ramadan, holidays, weekends)
│   └── app_common.py # cached data/model loaders for the UI
├── views/                  # one file per page
│   ├── dashboard.py · household.py · estimator.py
│   └── my_bills.py · calculator.py · model_info.py
├── tests/test_tariff.py    # tariff engine unit tests (4/4 passing)
├── generate_data.py        # regenerates the dataset from weather + profiles
└── train_model.py          # retrains the model (also in model_training.ipynb)
```

Design rule: **UI (views) alag, engine (src) alag.** Tariff ya model badlo to
sirf `src/`/`config/` change karo — saaray pages khud update ho jatay hain.

## Key results

- **Dataset:** 200 households × 1,065 days (Jan 2024 – Nov 2026) = 213,000 rows
- **Model (2026 test):** daily MAE 0.79 kWh, R² 0.959; new-home monthly error ≈ 12.5%
- **Anomaly detection:** precision 0.88 · recall 0.86 · F1 0.87 (86/90 fault episodes caught)
- **Tariff (2 kW):** 200 units Protected Rs 4,601 · Unprotected Rs 9,367 · 300 units Rs 15,320

## Deploy free (permanent)

1. Is folder ki files GitHub repository mein upload karo (zip nahi, files).
2. [share.streamlit.io](https://share.streamlit.io) par repo connect karo —
   main branch, `app.py`, Python 3.12 select karo.
3. App public ho jayegi — link kabhi band nahi hoga jab tak repo hai.
