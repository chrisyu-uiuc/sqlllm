# AI-Powered Data Analytics and Time-Series Forecasting for Fixed Asset Management

## Overview

This project demonstrates an end-to-end framework for integrating AI-driven data analytics and time-series forecasting into an existing Fixed Asset Management system (StandardAMS_SPIT3). The framework transforms natural language questions into SQL queries, generates structured datasets, performs exploratory data analysis, and delivers predictive forecasts using machine learning.

The system was developed as part of a research initiative (May–October 2025) examining the potential of large language models (LLMs) and time-series forecasting methods for asset management operations.

## Framework Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                        End-to-End Pipeline                          │
│                                                                     │
│  1. Text-to-SQL    2. SQL-to-Data    3. EDA         4. Prediction   │
│  ┌────────────┐   ┌────────────┐   ┌───────────┐  ┌─────────────┐  │
│  │ Natural    │   │ Execute    │   │ Quality   │  │ XGBoost     │  │
│  │ Language ──┼──>│ SQL on   ──┼──>│ Checks, ──┼─>│ & Random    │  │
│  │ Question   │   │ MSSQL,     │   │ Outliers, │  │ Forest      │  │
│  │   ↓        │   │ Export CSV │   │ Features  │  │ Regressors  │  │
│  │ LLM → SQL  │   │            │   │           │  │   ↓         │  │
│  └────────────┘   └────────────┘   └───────────┘  │ 30-Day      │  │
│   text_to_sql.py   sql_to_csv.py    eda.py        │ Forecast    │  │
│                                                    └─────────────┘  │
│                                                     predict.py      │
└─────────────────────────────────────────────────────────────────────┘
```

## Literature Research

Between May and October 2025, we conducted an examination of database-oriented data analytics and time-series forecasting methods to explore their potential for integration with our existing Fixed Asset Management system.

Our research covered:

- **LLM Text-to-SQL**: Large language model driven data and graph generation using an OpenAI-compatible API (NVIDIA NIM, `openai/gpt-oss-120b`)
- **Agentic Coding Tools**: Google Colab with Gemini 2.5 and Amazon Kiro with Claude Sonnet 4 for AI-assisted development
- **Predictive Models**: XGBoost and Random Forest regressors for time-series forecasting
- **Model Selection**: AIC (Akaike Information Criterion) and BIC (Bayesian Information Criterion) for model evaluation

## Framework Development

### Component 1: LLM Text-to-SQL (`text_to_sql.py`)

An AI-powered tool that enables users to generate meaningful SQL queries using natural language. The LLM receives the user's question along with comprehensive database schema metadata (44 tables, column types, implicit relationships via the RoNo convention) and produces valid T-SQL queries.

**Example**:
```
User:  "What are the top 10 most expensive assets with brand and model?"
LLM:   SELECT TOP 10 AssetName, Brand, ModelNo, Cost FROM tblAsset ORDER BY Cost DESC
```

**Safety**: The system prompt restricts the LLM to SELECT statements only — INSERT, UPDATE, DELETE, DROP, and all DDL/DML are explicitly prohibited.

### Component 2: SQL-to-Data Generation (`sql_to_csv.py`)

A program that executes AI-generated SQL against the MSSQL database and converts the results into complete datasets in CSV format, compatible with modern analytics tools. Results are displayed in the terminal and optionally exported to the `output/` directory.

### Component 3: AI-Powered Exploratory Data Analysis (`eda.py`)

Using AI coding tools and datasets generated in the previous steps, the EDA pipeline performs eight steps:

| Step | Description |
|------|-------------|
| 1. Forecasting Goal | Define the prediction target and horizon |
| 2. Preview Raw Data | Inspect shape, date range, descriptive statistics |
| 3. Data Quality Checks | Verify missing values, duplicates, negative values, date gaps |
| 4. Outlier Detection | Identify outliers using the IQR method; decide to keep or remove |
| 5. Correlation Analysis | Compute Pearson correlations and generate heatmap |
| 6. Distribution & Pattern Analysis | Examine distributions, day-of-week and monthly patterns, time-series trend |
| 7. Feature Engineering | Resample sparse data to daily frequency, create calendar features, lag variables, and rolling statistics |
| 8. Train/Test Split | Chronological 80/20 split to prevent data leakage |

**Key EDA Findings**:
- Only 12.8% of calendar days have recorded activity (87 out of 680 days)
- Data is bursty: median 51 changes/day on active days, with spikes up to 208
- Strong correlation between total changes and unique assets (r = 0.80)
- Activity is weekday-only; no weekend operations recorded
- 17 features engineered: 4 calendar, 5 lag, 6 rolling statistics, 2 raw metrics

**Charts Produced** (saved to `output/`):

| Chart | Description |
|-------|-------------|
| `eda_boxplots.png` | Box plots for outlier detection using IQR method |
| `eda_correlation_heatmap.png` | Pearson correlation heatmap between variables |
| `eda_scatter_plots.png` | Pairwise scatter plots showing variable relationships |
| `eda_distributions.png` | Histograms with mean and median reference lines |
| `eda_day_of_week.png` | Average daily asset changes by day of week |
| `eda_monthly_pattern.png` | Monthly total asset changes over time |
| `eda_timeseries_trend.png` | Daily activity bars with 30-day rolling mean overlay |
| `eda_train_test_split.png` | Train/test split timeline and distribution comparison |

Detailed text descriptions of each chart are provided in `output/descriptive.md`.

### Component 4: Prediction (`predict.py`)

We used the generated data to calculate lag variables for relevant asset metrics and trained two models separately with default hyperparameters:

| Model | Type | Hyperparameters |
|-------|------|-----------------|
| **XGBoost Regressor** | Gradient boosting | n_estimators=100, defaults |
| **Random Forest Regressor** | Bagging ensemble | n_estimators=100, defaults |

**Forecasting approach**: Recursive multi-step forecasting — predict one day at a time, then feed the prediction back as input for the next day's lag and rolling features. This produces a complete 30-day forecast horizon.

**Charts Produced** (saved to `output/`):

| Chart | Description |
|-------|-------------|
| `pred_actual_vs_predicted.png` | Actual vs predicted values for both models on test data |
| `pred_residuals.png` | Residual scatter plots and distribution histograms |
| `pred_feature_importance.png` | Feature importance rankings for both models |
| `pred_forecast_30days.png` | 30-day future forecast with historical context |
| `pred_model_comparison.png` | Side-by-side MAE, MSE, and R² comparison |

Detailed text descriptions of each chart are provided in `output/pred_descriptive.md`.

## Testing and Validation

We evaluated the performance of our models on testing data (130 days, Nov 2025 – Mar 2026) using the following metrics:

| Model | MAE | MSE | R² |
|-------|-----|-----|-----|
| **XGBoost Regressor** | **2.38** | **115.48** | **0.8188** |
| Random Forest Regressor | 2.73 | 132.40 | 0.7923 |

**Results**: XGBoost Regressor generally performs better than Random Forest Regressor, achieving 12.9% lower MAE and explaining 82% of the variance in daily asset changes.

**Visual inspection** of predicted values against actual values confirmed that both models captured the underlying patterns in the data — correctly predicting zero activity on quiet days and producing spikes aligned with actual high-activity periods.

**Top predictive features**:
1. `unique_assets` (67–91% importance) — number of distinct assets modified
2. `rolling_std_14` — 14-day activity volatility
3. `lag_14` — activity level 2 weeks ago

**30-day forecast** (Mar 18 – Apr 16, 2026): Both models predict a clear weekly cycle with Monday as the busiest day (~53 changes) and zero activity on weekends, consistent with historical patterns.

## Project Structure

```
sqlllm/
├── config.py                  # Database and LLM API configuration
├── schema_metadata.py         # Schema metadata for 44 tables (descriptions,
│                              #   column types, implicit relationships, row counts)
├── text_to_sql.py             # LLM prompt engineering and SQL generation
├── sql_to_csv.py              # SQL executor and CSV exporter
├── main.py                    # Interactive CLI for text-to-SQL queries
├── eda.py                     # Exploratory Data Analysis pipeline
├── predict.py                 # Prediction and validation pipeline
└── output/
    ├── asset_log_daily.csv           # Raw extracted dataset (87 rows)
    ├── features_full.csv             # Engineered feature dataset (650 rows)
    ├── train.csv                     # Training set (520 rows)
    ├── test.csv                      # Testing set (130 rows)
    ├── forecast_30days.csv           # 30-day forecast from both models
    ├── descriptive.md                # EDA chart descriptions
    ├── pred_descriptive.md           # Prediction chart descriptions
    ├── eda_boxplots.png              # Outlier detection
    ├── eda_correlation_heatmap.png   # Correlation heatmap
    ├── eda_scatter_plots.png         # Scatter plots
    ├── eda_distributions.png         # Value distributions
    ├── eda_day_of_week.png           # Weekly activity pattern
    ├── eda_monthly_pattern.png       # Monthly activity trend
    ├── eda_timeseries_trend.png      # Time series with rolling mean
    ├── eda_train_test_split.png      # Train/test split visualisation
    ├── pred_actual_vs_predicted.png  # Actual vs predicted
    ├── pred_residuals.png            # Residual analysis
    ├── pred_feature_importance.png   # Feature importance
    ├── pred_forecast_30days.png      # 30-day forecast
    └── pred_model_comparison.png     # Model comparison
```

## Quick Start

### Prerequisites

- Python 3.10+
- MSSQL Server with the `StandardAMS_SPIT3` database
- NVIDIA NIM API key (or any OpenAI-compatible LLM endpoint)

### Installation

```bash
pip install pandas pymssql openai xgboost scikit-learn matplotlib seaborn
```

### Configuration

Edit `config.py` to set your database connection and LLM API credentials:

```python
DB_CONFIG = {
    "server": "127.0.0.1",
    "port": 1433,
    "user": "sa",
    "password": "YourPassword",
    "database": "StandardAMS_SPIT3",
}

LLM_CONFIG = {
    "base_url": "https://integrate.api.nvidia.com/v1",
    "api_key": "your-api-key",
    "model": "openai/gpt-oss-120b",
}
```

### Running the Pipeline

```bash
# Step 1: Interactive text-to-SQL queries (optional, for data exploration)
python3 main.py

# Step 2: Exploratory Data Analysis
python3 eda.py

# Step 3: Prediction and Validation
python3 predict.py
```

## Database Overview

StandardAMS_SPIT3 is a Fixed Asset Management System with 44 tables covering:

| Domain | Tables | Description |
|--------|--------|-------------|
| **Assets** | tblAsset, tblAsset_Doc, tblAsset_Pic, tblLabel | Core asset register, documents, photos, labels (RFID/QR/barcode) |
| **Organisation** | tblUsers, tblAccount, tblGroup, tblPermissionsSubsidiary | User profiles, login accounts, groups, permissions |
| **Locations & Categories** | tblLocation, tblCategory | Hierarchical trees for asset placement and classification |
| **Operations** | tblBorrow, tblReturn, tblDisposalApproval, tblAsset_Transfer, tblStockTakeDetails | Borrowing, returns, disposal, transfers, stock-takes |
| **Audit** | tblAsset_log, tblOperation_log | Asset change logs, user operation logs |
| **Reference** | tblStatus, tblSuppliers, tblFundingSource, tbl_Depreciation_rate | Statuses, suppliers, funding sources, depreciation rates |

Tables are linked via the `RoNo` (GUID business key) convention — no formal foreign keys exist in the database. Cross-table references use naming patterns such as `ARoNo` (asset), `URoNo` (user), and `TRoNo` (operation type).

## Use Case

**Asset Operations Activity Forecasting**: Predict daily asset change activity for the next 30 days based on historical patterns from the asset management audit log (`tblAsset_log`). This enables asset managers to anticipate busy operational periods, plan staffing, and schedule batch operations during expected low-activity windows.

## Technologies

| Component | Technology |
|-----------|-----------|
| Database | Microsoft SQL Server (T-SQL) |
| LLM API | NVIDIA NIM (OpenAI-compatible, `openai/gpt-oss-120b`) |
| Language | Python 3.10+ |
| ML Models | XGBoost Regressor, Random Forest Regressor (scikit-learn) |
| Data Processing | pandas, NumPy |
| Visualisation | matplotlib, seaborn |
| AI Coding Tools | Google Colab with Gemini 2.5, Amazon Kiro with Claude Sonnet 4 |
