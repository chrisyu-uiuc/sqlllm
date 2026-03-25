"""
Prediction & Testing/Validation
Asset Management System — Daily Asset Change Activity Forecasting

Part 1: Prediction
  - Load train/test datasets from EDA
  - Train XGBoost Regressor and Random Forest Regressor (default hyperparameters)
  - Predict on test set
  - Predict future 30-day horizon

Part 2: Testing & Validation
  - Evaluate with MAE, MSE, R²
  - Actual vs Predicted line charts
  - Residual analysis
  - Feature importance
  - Model comparison summary
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor

OUTPUT_DIR = "output"
os.makedirs(OUTPUT_DIR, exist_ok=True)
sns.set_style("whitegrid")

# ═══════════════════════════════════════════════════════════════════════════
# PART 1: PREDICTION
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("PART 1: PREDICTION")
print("=" * 70)

# ── 1a. Load Data ────────────────────────────────────────────────────────

print("\n--- 1a. Loading Data ---")
train = pd.read_csv(os.path.join(OUTPUT_DIR, "train.csv"), parse_dates=["date"])
test = pd.read_csv(os.path.join(OUTPUT_DIR, "test.csv"), parse_dates=["date"])
full = pd.read_csv(os.path.join(OUTPUT_DIR, "features_full.csv"), parse_dates=["date"])

target = "total_changes"
feature_cols = [c for c in train.columns if c not in ["date", target]]

X_train = train[feature_cols]
y_train = train[target]
X_test = test[feature_cols]
y_test = test[target]

print(f"""
Datasets loaded:
  Train: {X_train.shape[0]} rows x {X_train.shape[1]} features
         Period: {train['date'].min().date()} to {train['date'].max().date()}
  Test:  {X_test.shape[0]} rows x {X_test.shape[1]} features
         Period: {test['date'].min().date()} to {test['date'].max().date()}

Target: {target}
Features ({len(feature_cols)}): {feature_cols}
""")

# ── 1b. Train Models ────────────────────────────────────────────────────

print("--- 1b. Training Models (Default Hyperparameters) ---\n")

# XGBoost Regressor
print("  Training XGBoost Regressor...")
xgb_model = XGBRegressor(random_state=42, n_estimators=100)
xgb_model.fit(X_train, y_train)
print(f"  XGBoost trained. Parameters:")
print(f"    n_estimators  = {xgb_model.n_estimators}")
print(f"    max_depth     = {xgb_model.max_depth}")
print(f"    learning_rate = {xgb_model.learning_rate}")

# Random Forest Regressor
print("\n  Training Random Forest Regressor...")
rf_model = RandomForestRegressor(random_state=42, n_estimators=100)
rf_model.fit(X_train, y_train)
print(f"  Random Forest trained. Parameters:")
print(f"    n_estimators = {rf_model.n_estimators}")
print(f"    max_depth    = {rf_model.max_depth} (None = fully grown)")
print(f"    min_samples_split = {rf_model.min_samples_split}")

# ── 1c. Predict on Test Set ─────────────────────────────────────────────

print("\n--- 1c. Predictions on Test Set ---\n")

xgb_pred = xgb_model.predict(X_test)
rf_pred = rf_model.predict(X_test)

# Clip negative predictions to 0 (changes cannot be negative)
xgb_pred = np.clip(xgb_pred, 0, None)
rf_pred = np.clip(rf_pred, 0, None)

print(f"  XGBoost predictions: min={xgb_pred.min():.1f}, max={xgb_pred.max():.1f}, mean={xgb_pred.mean():.1f}")
print(f"  RF predictions:      min={rf_pred.min():.1f}, max={rf_pred.max():.1f}, mean={rf_pred.mean():.1f}")
print(f"  Actual test values:  min={y_test.min():.1f}, max={y_test.max():.1f}, mean={y_test.mean():.1f}")

# ── 1d. Predict Future 30 Days ──────────────────────────────────────────

print("\n--- 1d. Forecasting Next 30 Days ---")
print("""
Method: Recursive multi-step forecasting
  - Start from the last known date in the full dataset
  - For each future day, use the most recent available data
    to construct lag and rolling features
  - Predict one day at a time, then feed the prediction back
    as input for the next day's lag features
""")

# Build a working copy with all historical data
history = full.copy()
last_date = history["date"].max()
future_dates = pd.date_range(last_date + pd.Timedelta(days=1), periods=30, freq="D")

# For future days, use historical averages for unknown features
# Only consider active days (>0) to get realistic estimates per weekday
active = full[full[target] > 0].copy()
active["dow"] = active["date"].dt.dayofweek
avg_assets_by_dow = active.groupby("dow")["unique_assets"].mean().to_dict()
avg_users_by_dow = active.groupby("dow")["unique_users"].mean().to_dict()
overall_avg_assets = active["unique_assets"].mean()
overall_avg_users = active["unique_users"].mean()

print(f"  Historical averages for future estimation (active days only):")
print(f"    Overall: unique_assets={overall_avg_assets:.1f}, unique_users={overall_avg_users:.1f}")
print(f"    By weekday: assets={dict((k,round(v,1)) for k,v in avg_assets_by_dow.items())}")

xgb_future = []
rf_future = []

for future_date in future_dates:
    # Build features for this future date
    row = {}
    row["date"] = future_date
    dow = future_date.dayofweek
    # Weekends: 0 (no activity historically). Weekdays: use historical avg for that day
    if dow >= 5:
        row["unique_assets"] = 0
        row["unique_users"] = 0
    else:
        row["unique_assets"] = avg_assets_by_dow.get(dow, overall_avg_assets)
        row["unique_users"] = avg_users_by_dow.get(dow, overall_avg_users)

    # Calendar features
    row["day_of_week"] = future_date.dayofweek
    row["is_weekend"] = 1 if future_date.dayofweek >= 5 else 0
    row["month"] = future_date.month
    row["week_of_year"] = future_date.isocalendar()[1]

    # Lag features from history
    recent = history.set_index("date")["total_changes"]
    for lag in [1, 3, 7, 14, 30]:
        lag_date = future_date - pd.Timedelta(days=lag)
        if lag_date in recent.index:
            row[f"lag_{lag}"] = recent.loc[lag_date]
        else:
            row[f"lag_{lag}"] = 0.0

    # Rolling features from history
    hist_tc = history.set_index("date")["total_changes"].sort_index()
    for window in [7, 14, 30]:
        window_end = future_date - pd.Timedelta(days=1)
        window_start = window_end - pd.Timedelta(days=window - 1)
        window_data = hist_tc.loc[window_start:window_end]
        row[f"rolling_mean_{window}"] = window_data.mean() if len(window_data) > 0 else 0.0
        row[f"rolling_std_{window}"] = window_data.std() if len(window_data) > 1 else 0.0

    # Predict
    row_df = pd.DataFrame([row])
    X_future = row_df[feature_cols]

    xgb_val = max(0, float(xgb_model.predict(X_future)[0]))
    rf_val = max(0, float(rf_model.predict(X_future)[0]))

    xgb_future.append(xgb_val)
    rf_future.append(rf_val)

    # Add prediction back to history for next iteration (use XGBoost as primary)
    new_row = row.copy()
    new_row["total_changes"] = xgb_val
    history = pd.concat([history, pd.DataFrame([new_row])], ignore_index=True)

# Create future forecast DataFrame
forecast_df = pd.DataFrame({
    "date": future_dates,
    "xgb_prediction": xgb_future,
    "rf_prediction": rf_future,
})

print(f"  Forecast period: {future_dates[0].date()} to {future_dates[-1].date()} (30 days)")
print(f"\n  XGBoost forecast:")
print(f"    Total predicted changes: {sum(xgb_future):.0f}")
print(f"    Daily avg: {np.mean(xgb_future):.1f}, max: {max(xgb_future):.1f}")
print(f"\n  Random Forest forecast:")
print(f"    Total predicted changes: {sum(rf_future):.0f}")
print(f"    Daily avg: {np.mean(rf_future):.1f}, max: {max(rf_future):.1f}")

print(f"\n  Day-by-day forecast:")
print(f"  {'Date':12s} {'Day':10s} {'XGBoost':>10s} {'RF':>10s}")
print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10}")
for _, row in forecast_df.iterrows():
    day_name = row["date"].strftime("%A")
    print(f"  {row['date'].strftime('%Y-%m-%d')} {day_name:10s} {row['xgb_prediction']:10.1f} {row['rf_prediction']:10.1f}")

forecast_df.to_csv(os.path.join(OUTPUT_DIR, "forecast_30days.csv"), index=False)
print(f"\n  Saved: output/forecast_30days.csv")

# ═══════════════════════════════════════════════════════════════════════════
# PART 2: TESTING & VALIDATION
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("PART 2: TESTING & VALIDATION")
print("=" * 70)

# ── 2a. Evaluation Metrics ───────────────────────────────────────────────

print("\n--- 2a. Evaluation Metrics ---")
print("""
Metrics used:
  MAE  (Mean Absolute Error)  — Average absolute prediction error.
       Interpretable in the same unit as the target (number of changes).
       Lower is better.

  MSE  (Mean Squared Error)   — Average squared error.
       Penalises large errors more heavily than MAE.
       Lower is better.

  R²   (Coefficient of Determination) — Proportion of variance explained.
       1.0 = perfect prediction, 0.0 = predicts the mean, <0 = worse than mean.
""")

# Calculate metrics
metrics = {}
for name, preds in [("XGBoost", xgb_pred), ("Random Forest", rf_pred)]:
    mae = mean_absolute_error(y_test, preds)
    mse = mean_squared_error(y_test, preds)
    r2 = r2_score(y_test, preds)
    metrics[name] = {"MAE": mae, "MSE": mse, "R²": r2}

print(f"  {'Model':<16s} {'MAE':>10s} {'MSE':>12s} {'R²':>8s}")
print(f"  {'-'*16} {'-'*10} {'-'*12} {'-'*8}")
for name, m in metrics.items():
    print(f"  {name:<16s} {m['MAE']:10.2f} {m['MSE']:12.2f} {m['R²']:8.4f}")

# Determine winner
xgb_mae = metrics["XGBoost"]["MAE"]
rf_mae = metrics["Random Forest"]["MAE"]
if xgb_mae < rf_mae:
    winner = "XGBoost"
    pct_better = (rf_mae - xgb_mae) / rf_mae * 100
else:
    winner = "Random Forest"
    pct_better = (xgb_mae - rf_mae) / xgb_mae * 100

print(f"""
RESULT:
  {winner} Regressor performs better overall.
  MAE improvement: {pct_better:.1f}% lower error than the other model.

  XGBoost MAE of {metrics['XGBoost']['MAE']:.2f} means predictions are off by
  ~{metrics['XGBoost']['MAE']:.0f} asset changes on average.

  Random Forest MAE of {metrics['Random Forest']['MAE']:.2f} means predictions
  are off by ~{metrics['Random Forest']['MAE']:.0f} asset changes on average.
""")

# ── 2b. Actual vs Predicted — Line Charts ────────────────────────────────

print("--- 2b. Visual Inspection: Actual vs Predicted ---")

fig, axes = plt.subplots(2, 1, figsize=(14, 10))

# XGBoost
axes[0].plot(test["date"], y_test, color="black", linewidth=1.5, label="Actual", alpha=0.8)
axes[0].plot(test["date"], xgb_pred, color="#e74c3c", linewidth=1.5, linestyle="--", label="XGBoost Predicted", alpha=0.8)
axes[0].fill_between(test["date"], y_test, xgb_pred, alpha=0.15, color="#e74c3c")
axes[0].set_title(f"XGBoost Regressor — Actual vs Predicted  (MAE={metrics['XGBoost']['MAE']:.2f}, R²={metrics['XGBoost']['R²']:.4f})",
                   fontweight="bold", fontsize=13)
axes[0].set_ylabel("Total Changes")
axes[0].legend(fontsize=11)
axes[0].grid(True, alpha=0.3)

# Random Forest
axes[1].plot(test["date"], y_test, color="black", linewidth=1.5, label="Actual", alpha=0.8)
axes[1].plot(test["date"], rf_pred, color="#3498db", linewidth=1.5, linestyle="--", label="RF Predicted", alpha=0.8)
axes[1].fill_between(test["date"], y_test, rf_pred, alpha=0.15, color="#3498db")
axes[1].set_title(f"Random Forest Regressor — Actual vs Predicted  (MAE={metrics['Random Forest']['MAE']:.2f}, R²={metrics['Random Forest']['R²']:.4f})",
                   fontweight="bold", fontsize=13)
axes[1].set_xlabel("Date")
axes[1].set_ylabel("Total Changes")
axes[1].legend(fontsize=11)
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pred_actual_vs_predicted.png"), dpi=150)
plt.close()
print("  Saved: output/pred_actual_vs_predicted.png")

# ── 2c. Residual Analysis ───────────────────────────────────────────────

print("\n--- 2c. Residual Analysis ---")

xgb_residuals = y_test.values - xgb_pred
rf_residuals = y_test.values - rf_pred

print(f"""
  Residual = Actual - Predicted
  Ideal: residuals should scatter randomly around zero with no pattern.

  XGBoost residuals:
    Mean: {xgb_residuals.mean():.2f} (close to 0 = low bias)
    Std:  {xgb_residuals.std():.2f}
    Min:  {xgb_residuals.min():.2f}, Max: {xgb_residuals.max():.2f}

  Random Forest residuals:
    Mean: {rf_residuals.mean():.2f}
    Std:  {rf_residuals.std():.2f}
    Min:  {rf_residuals.min():.2f}, Max: {rf_residuals.max():.2f}
""")

fig, axes = plt.subplots(2, 2, figsize=(14, 10))

# XGBoost residual scatter
axes[0, 0].scatter(xgb_pred, xgb_residuals, alpha=0.5, color="#e74c3c", edgecolors="white")
axes[0, 0].axhline(y=0, color="black", linestyle="-", linewidth=1)
axes[0, 0].set_title("XGBoost — Residuals vs Predicted", fontweight="bold")
axes[0, 0].set_xlabel("Predicted")
axes[0, 0].set_ylabel("Residual")
axes[0, 0].grid(True, alpha=0.3)

# XGBoost residual histogram
axes[0, 1].hist(xgb_residuals, bins=30, color="#e74c3c", alpha=0.7, edgecolor="white")
axes[0, 1].axvline(x=0, color="black", linestyle="-", linewidth=1)
axes[0, 1].set_title("XGBoost — Residual Distribution", fontweight="bold")
axes[0, 1].set_xlabel("Residual")
axes[0, 1].set_ylabel("Frequency")

# RF residual scatter
axes[1, 0].scatter(rf_pred, rf_residuals, alpha=0.5, color="#3498db", edgecolors="white")
axes[1, 0].axhline(y=0, color="black", linestyle="-", linewidth=1)
axes[1, 0].set_title("Random Forest — Residuals vs Predicted", fontweight="bold")
axes[1, 0].set_xlabel("Predicted")
axes[1, 0].set_ylabel("Residual")
axes[1, 0].grid(True, alpha=0.3)

# RF residual histogram
axes[1, 1].hist(rf_residuals, bins=30, color="#3498db", alpha=0.7, edgecolor="white")
axes[1, 1].axvline(x=0, color="black", linestyle="-", linewidth=1)
axes[1, 1].set_title("Random Forest — Residual Distribution", fontweight="bold")
axes[1, 1].set_xlabel("Residual")
axes[1, 1].set_ylabel("Frequency")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pred_residuals.png"), dpi=150)
plt.close()
print("  Saved: output/pred_residuals.png")

# ── 2d. Feature Importance ───────────────────────────────────────────────

print("--- 2d. Feature Importance ---\n")

# XGBoost feature importance
xgb_importance = pd.Series(xgb_model.feature_importances_, index=feature_cols).sort_values(ascending=True)

# RF feature importance
rf_importance = pd.Series(rf_model.feature_importances_, index=feature_cols).sort_values(ascending=True)

print("  XGBoost — Top 5 Features:")
for feat, imp in xgb_importance.tail(5).iloc[::-1].items():
    print(f"    {feat:25s}  importance: {imp:.4f}")

print("\n  Random Forest — Top 5 Features:")
for feat, imp in rf_importance.tail(5).iloc[::-1].items():
    print(f"    {feat:25s}  importance: {imp:.4f}")

fig, axes = plt.subplots(1, 2, figsize=(14, 7))

axes[0].barh(xgb_importance.index, xgb_importance.values, color="#e74c3c", alpha=0.7)
axes[0].set_title("XGBoost — Feature Importance", fontweight="bold", fontsize=13)
axes[0].set_xlabel("Importance Score")

axes[1].barh(rf_importance.index, rf_importance.values, color="#3498db", alpha=0.7)
axes[1].set_title("Random Forest — Feature Importance", fontweight="bold", fontsize=13)
axes[1].set_xlabel("Importance Score")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pred_feature_importance.png"), dpi=150)
plt.close()
print("\n  Saved: output/pred_feature_importance.png")

# ── 2e. Future 30-Day Forecast Visualisation ─────────────────────────────

print("\n--- 2e. 30-Day Forecast Visualisation ---")

# Show last 60 days of actual data + 30 days forecast
recent = full.tail(60).copy()

fig, ax = plt.subplots(figsize=(14, 6))
ax.plot(recent["date"], recent[target], color="black", linewidth=1.5,
        label="Historical (actual)", marker="o", markersize=3)
ax.plot(forecast_df["date"], forecast_df["xgb_prediction"], color="#e74c3c",
        linewidth=2, linestyle="--", label="XGBoost Forecast", marker="s", markersize=4)
ax.plot(forecast_df["date"], forecast_df["rf_prediction"], color="#3498db",
        linewidth=2, linestyle="--", label="RF Forecast", marker="^", markersize=4)
ax.axvline(x=full["date"].max(), color="gray", linestyle=":", linewidth=2, label="Forecast Start")

# Shade weekends in forecast period
for d in forecast_df["date"]:
    if d.dayofweek >= 5:
        ax.axvspan(d - pd.Timedelta(hours=12), d + pd.Timedelta(hours=12),
                   alpha=0.08, color="gray")

ax.set_title("30-Day Forecast: XGBoost vs Random Forest", fontweight="bold", fontsize=14)
ax.set_xlabel("Date")
ax.set_ylabel("Total Changes (predicted)")
ax.legend(fontsize=11)
ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pred_forecast_30days.png"), dpi=150)
plt.close()
print("  Saved: output/pred_forecast_30days.png")

# ── 2f. Side-by-Side Model Comparison ────────────────────────────────────

print("\n--- 2f. Model Comparison Summary ---")

fig, axes = plt.subplots(1, 3, figsize=(15, 5))

# MAE comparison
models = ["XGBoost", "Random Forest"]
mae_vals = [metrics["XGBoost"]["MAE"], metrics["Random Forest"]["MAE"]]
colors = ["#e74c3c", "#3498db"]
bars = axes[0].bar(models, mae_vals, color=colors, alpha=0.7, edgecolor="white")
for bar, val in zip(bars, mae_vals):
    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                 f"{val:.2f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
axes[0].set_title("MAE (Lower = Better)", fontweight="bold", fontsize=13)
axes[0].set_ylabel("Mean Absolute Error")

# MSE comparison
mse_vals = [metrics["XGBoost"]["MSE"], metrics["Random Forest"]["MSE"]]
bars = axes[1].bar(models, mse_vals, color=colors, alpha=0.7, edgecolor="white")
for bar, val in zip(bars, mse_vals):
    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                 f"{val:.1f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
axes[1].set_title("MSE (Lower = Better)", fontweight="bold", fontsize=13)
axes[1].set_ylabel("Mean Squared Error")

# R² comparison
r2_vals = [metrics["XGBoost"]["R²"], metrics["Random Forest"]["R²"]]
bars = axes[2].bar(models, r2_vals, color=colors, alpha=0.7, edgecolor="white")
for bar, val in zip(bars, r2_vals):
    axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.005,
                 f"{val:.4f}", ha="center", va="bottom", fontweight="bold", fontsize=12)
axes[2].set_title("R² Score (Higher = Better)", fontweight="bold", fontsize=13)
axes[2].set_ylabel("R² Score")

plt.suptitle("Model Comparison: XGBoost vs Random Forest", fontweight="bold", fontsize=15, y=1.02)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "pred_model_comparison.png"), dpi=150, bbox_inches="tight")
plt.close()
print("  Saved: output/pred_model_comparison.png")

# ═══════════════════════════════════════════════════════════════════════════
# FINAL SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("PREDICTION & VALIDATION COMPLETE — SUMMARY")
print("=" * 70)
print(f"""
MODELS TRAINED:
  1. XGBoost Regressor  (n_estimators=100, default hyperparameters)
  2. Random Forest Regressor (n_estimators=100, default hyperparameters)

TEST SET EVALUATION:
  ┌──────────────────┬──────────┬──────────────┬──────────┐
  │ Model            │ MAE      │ MSE          │ R²       │
  ├──────────────────┼──────────┼──────────────┼──────────┤
  │ XGBoost          │ {metrics['XGBoost']['MAE']:8.2f} │ {metrics['XGBoost']['MSE']:12.2f} │ {metrics['XGBoost']['R²']:8.4f} │
  │ Random Forest    │ {metrics['Random Forest']['MAE']:8.2f} │ {metrics['Random Forest']['MSE']:12.2f} │ {metrics['Random Forest']['R²']:8.4f} │
  └──────────────────┴──────────┴──────────────┴──────────┘

CONCLUSION:
  {winner} Regressor generally performs better than the other model,
  with {pct_better:.1f}% lower MAE.

30-DAY FORECAST:
  Period: {future_dates[0].date()} to {future_dates[-1].date()}
  XGBoost total: {sum(xgb_future):.0f} changes | RF total: {sum(rf_future):.0f} changes

TOP PREDICTIVE FEATURES:
  1. {xgb_importance.index[-1]}
  2. {xgb_importance.index[-2]}
  3. {xgb_importance.index[-3]}

CHARTS GENERATED:
  output/pred_actual_vs_predicted.png  — Actual vs predicted (both models)
  output/pred_residuals.png            — Residual scatter + distribution
  output/pred_feature_importance.png   — Feature importance (both models)
  output/pred_forecast_30days.png      — 30-day future forecast
  output/pred_model_comparison.png     — Side-by-side metric comparison

DATA SAVED:
  output/forecast_30days.csv           — 30-day predictions from both models
""")
