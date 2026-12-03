# Gold Price Prediction using Random Forest Regression

A machine learning project that predicts the daily price of gold (GLD ETF) from the prices of other financial instruments, using a Random Forest Regressor.

---

## Table of Contents

- [Overview](#overview)
- [Dataset](#dataset)
- [Project Workflow](#project-workflow)
- [Feature Correlation](#feature-correlation)
- [Model](#model)
- [Results](#results)
- [Project Structure](#project-structure)
- [Getting Started](#getting-started)
- [Limitations](#limitations)
- [Future Work](#future-work)
- [License](#license)

---

## Overview

Gold is often seen as a hedge against market uncertainty, and its price tends to move alongside other assets such as silver, equities, and currencies. This project uses that relationship to predict the price of gold (`GLD`) from four related market indicators:

| Feature   | Description                          |
|-----------|--------------------------------------|
| `SPX`     | S&P 500 index                        |
| `USO`     | United States Oil Fund (crude oil)   |
| `SLV`     | iShares Silver Trust (silver)        |
| `EUR/USD` | Euro to US dollar exchange rate      |

**Target variable:** `GLD` (SPDR Gold Shares ETF price)

---

## Dataset

The dataset contains daily records of the five price series above.

- **Rows:** 2,290
- **Columns:** 6 (`Date`, `SPX`, `GLD`, `USO`, `SLV`, `EUR/USD`)
- **Date range:** 2 January 2008 to 16 May 2018
- **Missing values:** None

The file used by the notebook is `gld_price_data.csv`. It is not included in this repository, so place it in the `data/` folder before running the notebook (see [Getting Started](#getting-started)).

---

## Project Workflow

The end-to-end pipeline is shown below.

```mermaid
flowchart LR
    A[("Raw CSV<br/>gld_price_data.csv")] --> B["Load data<br/>pandas DataFrame"]
    B --> C["Exploratory analysis<br/>shape, info, describe,<br/>missing values"]
    C --> D["Correlation analysis<br/>heatmap + GLD correlations"]
    D --> E["Split features & target<br/>X = SPX, USO, SLV, EUR/USD<br/>Y = GLD"]
    E --> F["Train / test split<br/>80% train, 20% test<br/>random_state = 2"]
    F --> G["Train model<br/>RandomForestRegressor<br/>n_estimators = 100"]
    G --> H["Predict on test set"]
    H --> I["Evaluate<br/>R² score"]
    H --> J["Visualise<br/>actual vs predicted"]

    style A fill:#e3f2fd,stroke:#1565c0
    style G fill:#e8f5e9,stroke:#2e7d32
    style I fill:#fff3e0,stroke:#ef6c00
```

### Steps

1. **Data collection and processing:** Load the CSV into a pandas DataFrame and check its shape, data types, and missing values.
2. **Exploratory analysis:** Summarise the data with `describe()` and plot the distribution of `GLD` prices.
3. **Correlation analysis:** Compute the correlation matrix and visualise it as a heatmap.
4. **Feature and target split:** Drop `Date` and `GLD` from the features; use `GLD` as the target.
5. **Train/test split:** Hold out 20% of the data for testing.
6. **Model training:** Fit a Random Forest Regressor with 100 trees.
7. **Evaluation:** Predict on the test set, compute the R² score, and plot predicted against actual prices.

---

## Feature Correlation

The correlation of each variable with `GLD` (computed on the full dataset) explains why the model relies mainly on silver:

```mermaid
xychart-beta horizontal
    title "Correlation with GLD price"
    x-axis ["EUR/USD", "SPX", "USO", "SLV"]
    y-axis "Pearson correlation" -0.3 --> 1.0
    bar [-0.02, 0.05, -0.19, 0.87]
```

| Feature   | Correlation with GLD | Interpretation                          |
|-----------|---------------------:|-----------------------------------------|
| `SLV`     |              0.8666  | Strong positive correlation             |
| `SPX`     |              0.0493  | Negligible correlation                  |
| `USO`     |             -0.1864  | Weak negative correlation               |
| `EUR/USD` |             -0.0244  | Negligible correlation                  |

---

## Model

**Algorithm:** `RandomForestRegressor` from scikit-learn

**Key settings:**

| Parameter       | Value |
|-----------------|-------|
| `n_estimators`  | 100   |
| `test_size`     | 0.2   |
| `random_state`  | 2     |

A Random Forest builds many decision trees on random subsets of the data and averages their outputs. This makes it well suited to capturing non-linear relationships without heavy feature engineering.

---

## Results

| Metric | Value  |
|--------|--------|
| R²     | 0.9898 |

An R² of about 0.99 means the model explains roughly 99% of the variance in the test-set gold prices. The notebook also plots predicted prices against actual prices across the test set, and the two curves track each other closely.

---

## Project Structure

```
gold-price-prediction/
├── data/
│   └── gld_price_data.csv          # Dataset (not tracked, see Getting Started)
├── notebooks/
│   └── gold_price_predication.ipynb # Main analysis and model notebook
├── README.md
├── requirements.txt
└── .gitignore
```

---

## Getting Started

### Prerequisites

- Python 3.8 or newer
- pip

### Installation

```bash
git clone https://github.com/<your-username>/gold-price-prediction.git
cd gold-price-prediction
pip install -r requirements.txt
```

### Running the notebook

1. Place `gld_price_data.csv` in the `data/` folder.
2. Launch Jupyter:
   ```bash
   jupyter notebook notebooks/gold_price_predication.ipynb
   ```
3. Run all cells.

> **Note:** The original notebook was written for Google Colab and reads the file from `/content/gld_price_data.csv`. To run it locally, change that line to `pd.read_csv('../data/gld_price_data.csv')`.

### Dependencies

```
numpy
pandas
matplotlib
seaborn
scikit-learn
```

---

## Limitations

- **Random split on time-series data.** The train/test split is random, so the model may be tested on dates that fall between training dates. A chronological split (train on earlier dates, test on later ones) would give a more realistic estimate of future performance.
- **No hyperparameter tuning.** The model uses default settings apart from `n_estimators`.
- **Single-day, same-day features.** The model uses prices from the same day it predicts, so it is not a forecasting tool for future prices.
- **Limited time range.** The dataset covers about ten years and does not include macroeconomic variables such as interest rates or inflation.
- **Not financial advice.** This project is for learning and experimentation only.

---

## Future Work

- Use a chronological train/test split and time-series cross-validation.
- Tune hyperparameters with `GridSearchCV` or `RandomizedSearchCV`.
- Compare against other models such as Linear Regression, Gradient Boosting, and LSTM networks.
- Add more features such as interest rates, inflation indicators, and volatility indices.
- Package the model and expose it through a simple API or dashboard.

---

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.

---

## Acknowledgements

- Dataset: daily gold, silver, oil, S&P 500, and EUR/USD prices (2008 to 2018).
- Libraries: scikit-learn, pandas, NumPy, Matplotlib, and Seaborn.
