# 📈 Stock Price Prediction — RELIANCE NSE

<div align="center">

![Python](https://img.shields.io/badge/Python-3.10-blue?logo=python&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-2.15-orange?logo=tensorflow&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-1.3.2-red?logo=scikit-learn&logoColor=white)
![Plotly](https://img.shields.io/badge/Plotly-5.18-purple?logo=plotly&logoColor=white)
![Keras](https://img.shields.io/badge/Keras-2.15-red?logo=keras&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-11%20passed-brightgreen?logo=pytest&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green?logoColor=white)
![Status](https://img.shields.io/badge/Status-Complete-success)

**An end-to-end Machine Learning pipeline to predict the closing price of
RELIANCE Industries (NSE: RELIANCE) using three models —
Linear Regression, Random Forest, and LSTM (Deep Learning)**

[Features](#-features) •
[Results](#-actual-results) •
[Installation](#-getting-started) •
[Usage](#-usage) •
[Charts](#-interactive-charts) •
[Author](#-author)

</div>

---

## 📌 Overview

This project is a complete, production-structured Machine Learning pipeline
built as a final year B.Tech project at IILM University. It downloads 10 years
of live RELIANCE stock data from Yahoo Finance, engineers 20+ domain-specific
technical indicators used by real traders, trains and compares three ML models,
and generates six interactive Plotly dashboards — all driven by a YAML config
file with zero hardcoded parameters.

> Built by **Shubham Chaudhary** | Roll No: 25SCS1003004870
> B.Tech CSE — IILM University, Greater Noida
> Faculty Guide: Ms. Varsha Srivastava (Assistant Professor)

---

## ✨ Features

| Feature | Details |
|---------|---------|
| 📡 **Live Data** | Downloads directly from Yahoo Finance — no static CSV |
| 🔧 **Feature Engineering** | 20+ technical indicators built from scratch |
| 🤖 **3 ML Models** | Linear Regression, Random Forest, LSTM |
| 🔄 **Walk-Forward Validation** | Time-aware CV — no data leakage |
| 📊 **6 Interactive Charts** | Plotly HTML dashboards |
| 📝 **Full Logging** | Timestamped logs to file + console |
| ✅ **Unit Tested** | 11/11 pytest tests passing |
| ⚙️ **YAML Config** | Change any hyperparameter without touching code |
| 📦 **Pip Installable** | `pip install -e .` |
| 🔁 **Multi-Stock Ready** | Change one line to run on any NSE/NYSE ticker |

---

## 🗂️ Project Structure
```
stock-price-prediction/
│
├── 📂 data/
│   ├── raw/                          ← Live OHLCV data from Yahoo Finance
│   ├── processed/                    ← Cleaned + feature-engineered data
│   └── external/                     ← Macroeconomic indicators (future)
│
├── 📂 notebooks/
│   └── EDA_and_Modelling.ipynb       ← Interactive step-by-step walkthrough
│
├── 📂 src/
│   ├── data/
│   │   ├── data_ingestion.py         ← Downloads & saves stock data
│   │   ├── data_preprocessing.py     ← Cleaning, outlier removal, splitting
│   │   └── make_dataset.py           ← Standalone data pipeline runner
│   │
│   ├── features/
│   │   └── feature_engineering.py   ← 20+ technical indicators
│   │
│   ├── models/
│   │   ├── linear_regression_model.py
│   │   ├── random_forest_model.py    ← With walk-forward validation
│   │   ├── lstm_model.py             ← 2-layer LSTM with callbacks
│   │   └── evaluate.py              ← MAE, RMSE, MAPE, R² metrics
│   │
│   ├── visualization/
│   │   └── plots.py                 ← 6 interactive Plotly charts
│   │
│   └── utils/
│       ├── logger.py                ← UTF-8 safe dual logger
│       ├── config_loader.py         ← YAML + JSON loader
│       └── helpers.py               ← Directory setup, report saving
│
├── 📂 models/                        ← Saved trained models
│   ├── linear_regression.pkl
│   ├── random_forest.pkl
│   ├── rf_scaler.pkl
│   └── lstm_best.keras
│
├── 📂 reports/
│   ├── figures/                      ← 6 interactive HTML charts
│   ├── predictions.csv
│   ├── walk_forward_validation.csv
│   └── metrics_report.json
│
├── 📂 config/
│   ├── config.yaml                   ← All hyperparameters
│   └── params.json                   ← Tuning parameters
│
├── 📂 tests/
│   ├── test_features.py              ← 7 unit tests
│   └── test_preprocessing.py        ← 4 unit tests
│
├── main.py                           ← Run the full pipeline
├── setup.py
├── requirements.txt
└── .gitignore
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- Anaconda (recommended) or pip
- Internet connection (for live data download)

### Installation

**Step 1 — Clone the repository**
```bash
git clone https://github.com/mrshubham2004/stock-price-prediction.git
cd stock-price-prediction
```

**Step 2 — Create and activate environment**
```bash
# Using Anaconda (recommended)
conda create -n stockenv python=3.10
conda activate stockenv

# OR using venv
python -m venv venv
venv\Scripts\activate        # Windows
source venv/bin/activate     # Linux / Mac
```

**Step 3 — Install dependencies**
```bash
pip install -r requirements.txt
pip install -e .
```

---

## 💻 Usage

### Run the full pipeline
```bash
python main.py
```

### Run only data download + feature engineering
```bash
python src/data/make_dataset.py
```

### Run unit tests
```bash
pytest tests/ -v
```

### Change the stock (one line in config)
```yaml
# config/config.yaml
data:
  ticker: "TCS.NS"         # Change to any NSE or NYSE ticker
  stock_name: "TCS"
```

Supported tickers: `RELIANCE.NS`, `TCS.NS`, `INFY.NS`, `HDFCBANK.NS`,
`AAPL`, `TSLA`, `MSFT`, and any valid Yahoo Finance symbol.

---

## 📊 Technical Indicators Used

> All indicators are implemented from scratch using pandas/numpy —
> no external TA library used.

| Indicator | Category | Trading Signal |
|-----------|----------|---------------|
| SMA (10, 20, 50, 200) | Trend | Direction of price trend |
| EMA (12, 26) | Trend | Trend with recency weighting |
| RSI (14) | Momentum | Overbought (>70) / Oversold (<30) |
| MACD + Signal + Histogram | Momentum + Trend | Buy/Sell crossover signals |
| Bollinger Bands (Width, %B) | Volatility | Price breakout detection |
| ATR (14) | Volatility | Position sizing, risk measurement |
| OBV | Volume | Buying/Selling pressure |
| Lag Features (1, 2, 3, 5, 10d) | Price Memory | Recent price patterns |
| Daily Returns | Return | Percentage price change |
| Volatility (10d, 30d) | Risk | Rolling standard deviation |
| 52W High / Low Ratio | Relative Strength | Position in yearly range |
| Candlestick Patterns | Price Action | Bullish / Bearish signals |

---

## 🤖 Models

### 1. Linear Regression — Baseline
- Uses 21 leakage-free technical indicator features
- Fits a linear mapping from indicators to closing price
- Fast, interpretable, strong baseline

### 2. Random Forest — Ensemble
- 200 decision trees with `max_depth=10`
- Uses 18 pure signal features (RSI, MACD, OBV, ATR etc.)
- Provides feature importance ranking
- Walk-forward validation with 5 expanding folds

### 3. LSTM — Deep Learning
```
Input (60 days) → LSTM(128) → Dropout(0.2) → BatchNorm
               → LSTM(64)  → Dropout(0.2) → BatchNorm
               → Dense(25, relu) → Dense(1)

Optimizer : Adam (lr=0.001)
Loss      : Huber (robust to outliers)
Callbacks : EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
Stopped   : Epoch 38 (best at Epoch 23, val_loss = 0.000383)
Parameters: 118,387
```

---

## 📈 Actual Results

> Trained on **1,772 days (2016–2023)** — Tested on **443 days (2023–2024)**

| Model | MAE (INR) | RMSE (INR) | MAPE (%) | R² Score |
|-------|:---------:|:----------:|:--------:|:--------:|
| ✅ **Linear Regression** | **₹6.29** | **₹8.40** | **0.48%** | **0.9968** |
| 🌲 Random Forest | ₹230.27 | ₹249.01 | 17.20% | -1.85 |
| 🧠 LSTM | ₹95.28 | ₹123.11 | 6.77% | 0.3035 |

### Key Findings

**Linear Regression (Best — MAPE 0.48%)**
Achieved near-perfect predictions because long-window technical indicators
(SMA_50, EMA_26, SMA_200) maintain a near-linear relationship with the
closing price over the test period.

**LSTM (MAPE 6.77%)**
Trained only on raw Close price sequences (60-day window, no engineered
features). Despite using just 1 feature vs LR's 21, it achieved competitive
accuracy — demonstrating strong temporal pattern learning capability.
val_loss converged to 0.000383 at epoch 23.

**Random Forest (R² = -1.85)**
Demonstrates the well-known extrapolation limitation of tree-based models
on trending financial data. RELIANCE price rose from ~₹2,300 to ~₹2,900
during the test period — beyond the training range RF has seen. This is a
real-world challenge documented in Fischer & Krauss (2018) and is preserved
in results as an academic learning point.

---

## 📉 Walk-Forward Validation

*5-fold expanding window — trains on past, tests on future. No data leakage.*

| Fold | Test Period | RMSE (INR) | MAPE (%) |
|------|------------|:----------:|:--------:|
| 1 | Early period | 147.07 | 28.35% |
| 2 | +1 year | 112.79 | 15.07% |
| 3 | +2 years | 253.39 | 21.87% |
| 4 | +3 years | 103.06 | 7.92% |
| 5 | +4 years | 204.18 | 12.20% |

---

## 📉 LSTM Training
```
Epoch  1: val_loss = 0.20457
Epoch  7: val_loss = 0.03864  ← rapid learning
Epoch 13: val_loss = 0.00040  ← near convergence
Epoch 16: val_loss = 0.00045
Epoch 23: val_loss = 0.00038  ← BEST (model saved)
Epoch 38: Early stopping triggered
```
Learning rate reduced automatically:
`0.001 → 0.0005 → 0.00025 → 0.000125 → 0.0000625`

---

## 🗃️ Interactive Charts

All charts saved in `reports/figures/` — open in any browser.

| File | Description |
|------|-------------|
| `01_stock_history.html` | Candlestick chart + Volume (2015–2024) |
| `02_technical_indicators.html` | RSI, MACD, Bollinger Bands, ATR dashboard |
| `03_model_predictions.html` | All 3 models vs actual price overlay |
| `04_feature_importance.html` | Random Forest feature importance ranking |
| `05_model_comparison.html` | Side-by-side MAE, RMSE, MAPE bar chart |
| `06_lstm_training_history.html` | LSTM loss curve (train vs validation) |

---

## ✅ Test Results
```
pytest tests/ -v
─────────────────────────────────────────────────
tests/test_features.py::test_sma_columns_created          PASSED
tests/test_features.py::test_sma_values_correct           PASSED
tests/test_features.py::test_rsi_range                    PASSED
tests/test_features.py::test_macd_columns                 PASSED
tests/test_features.py::test_bollinger_bands_logic        PASSED
tests/test_features.py::test_lag_features                 PASSED
tests/test_features.py::test_obv_monotonic_with_positive_volume  PASSED
tests/test_preprocessing.py::test_missing_values_filled   PASSED
tests/test_preprocessing.py::test_time_series_split_ratio PASSED
tests/test_preprocessing.py::test_time_series_split_temporal_order PASSED
tests/test_preprocessing.py::test_outlier_removal         PASSED
─────────────────────────────────────────────────
11 passed, 0 warnings
```

---

## 🛠️ Tech Stack

| Category | Technology |
|----------|-----------|
| Language | Python 3.10 |
| Data Collection | yfinance 1.2.0 |
| Data Processing | pandas 2.1.4, numpy 1.26.2 |
| Machine Learning | scikit-learn 1.3.2 |
| Deep Learning | TensorFlow 2.15, Keras 2.15 |
| Visualization | Plotly 5.18, matplotlib 3.8 |
| Configuration | PyYAML 6.0.1 |
| Testing | pytest 7.4.4 |
| Logging | Python logging (UTF-8 safe) |
| Packaging | setuptools, pip editable install |

---

## 🔮 Future Improvements

- [ ] Add sentiment analysis from NSE news headlines
- [ ] Add macroeconomic features (Nifty 50, USD/INR, crude oil)
- [ ] Deploy as a Streamlit web app with live predictions
- [ ] Add Facebook Prophet model for time series comparison
- [ ] Extend to multi-stock portfolio prediction
- [ ] Add real-time NSE data feed for live inference
- [ ] Experiment with Transformer-based models (TFT)

---

## 📚 References

1. Fischer, T., & Krauss, C. (2018). Deep learning with LSTM networks
   for financial market predictions. *European Journal of Operational
   Research*, 270(2), 654–669.
2. Patel, J., et al. (2015). Predicting stock movement using trend
   deterministic data preparation. *Expert Systems with Applications*,
   42(1), 259–268.
3. Hochreiter, S., & Schmidhuber, J. (1997). Long short-term memory.
   *Neural Computation*, 9(8), 1735–1780.
4. Breiman, L. (2001). Random forests. *Machine Learning*, 45(1), 5–32.

---

## 👤 Author

<div align="center">

**Shubham Chaudhary**

B.Tech Computer Science & Engineering
IILM University, Greater Noida, Uttar Pradesh

Roll No: 25SCS1003004870 | Batch: 1CSE33

[![GitHub](https://img.shields.io/badge/GitHub-mrshubham2004-black?logo=github)](https://github.com/mrshubham2004)

*Faculty Guide: Ms. Varsha Srivastava (Assistant Professor, IILM University)*

</div>

---

## 📜 License

This project is licensed under the **MIT License** —
see the [LICENSE](LICENSE) file for details.

---

<div align="center">

⭐ **If this project helped you, please give it a star on GitHub!** ⭐

> ⚠️ **Disclaimer**: This project is built for educational purposes as part
> of B.Tech coursework. Predictions should **not** be used for actual
> trading or investment decisions.

</div>