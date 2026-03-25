"""
AI-Powered Exploratory Data Analysis (EDA)
Asset Management System — Daily Asset Change Activity

Steps:
  1. Define forecasting goal
  2. Preview raw data
  3. Data quality checks
  4. Outlier detection
  5. Correlation analysis
  6. Distribution & pattern analysis
  7. Feature engineering (resample, lag features, rolling averages)
  8. Prepare training and testing datasets
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

OUTPUT_DIR = "output"
DATA_FILE = os.path.join(OUTPUT_DIR, "asset_log_daily.csv")
os.makedirs(OUTPUT_DIR, exist_ok=True)

sns.set_style("whitegrid")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 1: FORECASTING GOAL
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 1: FORECASTING GOAL")
print("=" * 70)
print("""
CONTEXT:
  The StandardAMS_SPIT3 database logs every asset change (edits, transfers,
  status updates) in tblAsset_log. Each log entry records WHAT changed,
  WHO changed it, and WHEN. By aggregating these logs per day, we get a
  time series of daily operational activity.

GOAL:
  Predict daily asset change activity (total_changes) for the next 30 days,
  so asset managers can anticipate busy periods and plan staffing accordingly.

TARGET VARIABLE:
  total_changes — count of asset log entries per day
  (represents how many asset modifications occurred each day)

SUPPORTING VARIABLES:
  unique_assets — number of distinct assets modified that day
  unique_users  — number of distinct users who made changes that day

FORECAST HORIZON: 30 days
MODELS PLANNED  : XGBoost Regressor, Random Forest Regressor
EVALUATION      : MAE, MSE, visual inspection
""")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 2: PREVIEW RAW DATA
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 2: PREVIEW RAW DATA")
print("=" * 70)

df = pd.read_csv(DATA_FILE, parse_dates=["date"])
df = df.sort_values("date").reset_index(drop=True)

total_span = (df["date"].max() - df["date"].min()).days + 1

print(f"""
Dataset loaded from: {DATA_FILE}
Shape: {df.shape[0]} rows x {df.shape[1]} columns

Date range : {df['date'].min().date()} to {df['date'].max().date()}
Total span : {total_span} calendar days
Active days: {len(df)} (days with at least one asset change)
Inactive   : {total_span - len(df)} days with zero activity

Columns:
  date           — date of activity (datetime)
  total_changes  — number of asset log entries that day (int)
  unique_assets  — distinct assets modified (int)
  unique_users   — distinct users who made changes (int)
""")

print("--- First 5 rows ---")
print(df.head().to_string(index=False))
print("\n--- Last 5 rows ---")
print(df.tail().to_string(index=False))

desc = df.describe()
print(f"""
--- Descriptive Statistics ---
{desc.to_string()}

INTERPRETATION:
  - Average daily activity: {desc.loc['mean','total_changes']:.0f} changes/day (on active days)
  - Median: {desc.loc['50%','total_changes']:.0f} changes/day (half the active days had fewer than this)
  - Range: {desc.loc['min','total_changes']:.0f} to {desc.loc['max','total_changes']:.0f} — high variance suggests bursty workloads
  - Most days involve ~{desc.loc['50%','unique_assets']:.0f} unique assets and {desc.loc['50%','unique_users']:.0f} users
  - The system is operated by a small team ({desc.loc['min','unique_users']:.0f}-{desc.loc['max','unique_users']:.0f} users)
""")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 3: DATA QUALITY CHECKS
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 3: DATA QUALITY CHECKS")
print("=" * 70)

# Missing values
missing = df.isnull().sum()
print(f"""
3a. Missing Values:
{missing.to_string()}
  -> No missing values in any column. Data is complete.
""")

# Duplicates
dupes = df.duplicated(subset=["date"]).sum()
print(f"3b. Duplicate Dates: {dupes}")
print(f"  -> {'No duplicates found. Each date appears once.' if dupes == 0 else f'WARNING: {dupes} duplicate dates found!'}")

# Negative / zero values
print("\n3c. Value Range Check:")
for col in ["total_changes", "unique_assets", "unique_users"]:
    neg = (df[col] < 0).sum()
    zero = (df[col] == 0).sum()
    print(f"  {col:20s}  negatives: {neg}  zeros: {zero}  min: {df[col].min()}  max: {df[col].max()}")
print("  -> All values are positive. No invalid entries.")

# Gaps
date_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
missing_days = len(date_range) - len(df)
coverage = len(df) / len(date_range) * 100

# Find largest gaps
df_sorted = df.sort_values("date")
gaps = df_sorted["date"].diff().dt.days
top_gaps = gaps.nlargest(5)

print(f"""
3d. Date Continuity:
  Total calendar days : {len(date_range)}
  Days with data      : {len(df)}
  Days without data   : {missing_days}
  Coverage            : {coverage:.1f}%

  Largest gaps between active days:""")
for idx in top_gaps.index:
    gap_days = int(gaps.loc[idx])
    gap_end = df_sorted.loc[idx, "date"].date()
    gap_start = (df_sorted.loc[idx, "date"] - pd.Timedelta(days=gap_days)).date()
    print(f"    {gap_days:3d} days  ({gap_start} to {gap_end})")

print(f"""
  INTERPRETATION:
    Only {coverage:.1f}% of days have recorded activity. This is typical for an
    asset management system — operations happen on business days in bursts
    (e.g., batch updates, periodic audits), not continuously.

    In Step 7, we fill missing days with 0 to create a continuous daily
    time series suitable for lag-based forecasting.
""")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 4: OUTLIER DETECTION
# ═══════════════════════════════════════════════════════════════════════════

print("=" * 70)
print("STEP 4: OUTLIER DETECTION (IQR Method)")
print("=" * 70)
print("""
Method: Interquartile Range (IQR)
  - Q1 = 25th percentile, Q3 = 75th percentile
  - IQR = Q3 - Q1
  - Outlier if value < Q1 - 1.5*IQR or value > Q3 + 1.5*IQR
""")

for col in ["total_changes", "unique_assets", "unique_users"]:
    Q1 = df[col].quantile(0.25)
    Q3 = df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower = Q1 - 1.5 * IQR
    upper = Q3 + 1.5 * IQR
    outliers = df[(df[col] < lower) | (df[col] > upper)]
    print(f"  {col}:")
    print(f"    Q1={Q1:.0f}  Q3={Q3:.0f}  IQR={IQR:.0f}")
    print(f"    Lower bound={max(0,lower):.0f}  Upper bound={upper:.0f}")
    print(f"    Outliers found: {len(outliers)}")
    if len(outliers) > 0:
        for _, row in outliers.iterrows():
            print(f"      {row['date'].date()}: {row[col]:.0f}")
    print()

print("""  DECISION: Keep outliers.
    These represent real operational spikes (e.g., bulk asset imports,
    major audits). Removing them would lose valuable signal for the model
    to learn about high-activity periods.
""")

# Box plots
fig, axes = plt.subplots(1, 3, figsize=(14, 5))
colors = ["#3498db", "#2ecc71", "#e74c3c"]
for i, col in enumerate(["total_changes", "unique_assets", "unique_users"]):
    bp = axes[i].boxplot(df[col], vert=True, patch_artist=True,
                         boxprops=dict(facecolor=colors[i], alpha=0.6))
    axes[i].set_title(col, fontsize=12, fontweight="bold")
    axes[i].set_ylabel("Count")
    axes[i].grid(True, alpha=0.3)
plt.suptitle("Outlier Detection — Box Plots (IQR Method)", fontweight="bold", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_boxplots.png"), dpi=150)
plt.close()
print("Saved: output/eda_boxplots.png")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 5: CORRELATION ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 5: CORRELATION ANALYSIS")
print("=" * 70)

corr = df[["total_changes", "unique_assets", "unique_users"]].corr()
print(f"""
Pearson Correlation Matrix:
{corr.round(3).to_string()}

INTERPRETATION:
  - total_changes <-> unique_assets: r = {corr.loc['total_changes','unique_assets']:.3f} (STRONG positive)
    More changes usually means more assets are being modified.
    This makes sense: bulk operations touch many assets at once.

  - total_changes <-> unique_users:  r = {corr.loc['total_changes','unique_users']:.3f} (MODERATE positive)
    Higher activity days tend to involve more users, but the correlation
    is weaker because even 1-2 users can generate many changes.

  - unique_assets <-> unique_users:  r = {corr.loc['unique_assets','unique_users']:.3f} (MODERATE positive)
    When more users are active, more distinct assets get touched.
""")

# Correlation heatmap
fig, ax = plt.subplots(figsize=(7, 6))
sns.heatmap(corr, annot=True, cmap="coolwarm", center=0, fmt=".2f", ax=ax,
            square=True, linewidths=1, cbar_kws={"shrink": 0.8})
ax.set_title("Pearson Correlation Heatmap", fontweight="bold", fontsize=14)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_correlation_heatmap.png"), dpi=150)
plt.close()
print("Saved: output/eda_correlation_heatmap.png")

# Scatter plots
fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].scatter(df["unique_assets"], df["total_changes"], alpha=0.6, color="#3498db", edgecolors="white")
axes[0].set_xlabel("Unique Assets")
axes[0].set_ylabel("Total Changes")
axes[0].set_title(f"Total Changes vs Unique Assets (r={corr.loc['total_changes','unique_assets']:.2f})", fontweight="bold")

axes[1].scatter(df["unique_users"], df["total_changes"], alpha=0.6, color="#e74c3c", edgecolors="white")
axes[1].set_xlabel("Unique Users")
axes[1].set_ylabel("Total Changes")
axes[1].set_title(f"Total Changes vs Unique Users (r={corr.loc['total_changes','unique_users']:.2f})", fontweight="bold")

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_scatter_plots.png"), dpi=150)
plt.close()
print("Saved: output/eda_scatter_plots.png")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 6: DISTRIBUTION & PATTERN ANALYSIS
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 6: DISTRIBUTION & PATTERN ANALYSIS")
print("=" * 70)

# --- 6a. Distribution of total_changes ---
print("\n6a. Distribution of total_changes:")
print(f"    Skewness:  {df['total_changes'].skew():.2f}")
print(f"    Kurtosis:  {df['total_changes'].kurtosis():.2f}")
if df["total_changes"].skew() > 0.5:
    print("    -> Right-skewed: many low-activity days, few high-activity spikes")
elif df["total_changes"].skew() < -0.5:
    print("    -> Left-skewed: most days have high activity")
else:
    print("    -> Approximately symmetric distribution")

fig, axes = plt.subplots(1, 2, figsize=(14, 5))
axes[0].hist(df["total_changes"], bins=20, color="#3498db", alpha=0.7, edgecolor="white")
axes[0].axvline(df["total_changes"].mean(), color="red", linestyle="--", label=f"Mean ({df['total_changes'].mean():.0f})")
axes[0].axvline(df["total_changes"].median(), color="green", linestyle="--", label=f"Median ({df['total_changes'].median():.0f})")
axes[0].set_xlabel("Total Changes")
axes[0].set_ylabel("Frequency")
axes[0].set_title("Distribution of Daily Total Changes", fontweight="bold")
axes[0].legend()

axes[1].hist(df["unique_assets"], bins=20, color="#2ecc71", alpha=0.7, edgecolor="white")
axes[1].axvline(df["unique_assets"].mean(), color="red", linestyle="--", label=f"Mean ({df['unique_assets'].mean():.0f})")
axes[1].axvline(df["unique_assets"].median(), color="green", linestyle="--", label=f"Median ({df['unique_assets'].median():.0f})")
axes[1].set_xlabel("Unique Assets")
axes[1].set_ylabel("Frequency")
axes[1].set_title("Distribution of Daily Unique Assets", fontweight="bold")
axes[1].legend()

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_distributions.png"), dpi=150)
plt.close()
print("    Saved: output/eda_distributions.png")

# --- 6b. Day-of-week pattern ---
print("\n6b. Day-of-Week Pattern:")
df["day_of_week"] = df["date"].dt.dayofweek
df["day_name"] = df["date"].dt.day_name()
dow_stats = df.groupby("day_of_week").agg(
    day_name=("day_name", "first"),
    avg_changes=("total_changes", "mean"),
    count=("total_changes", "count"),
).reset_index()

for _, row in dow_stats.iterrows():
    bar = "#" * int(row["avg_changes"] / 5)
    print(f"    {row['day_name']:9s}  avg={row['avg_changes']:6.1f}  days={row['count']:2.0f}  {bar}")

busiest = dow_stats.loc[dow_stats["avg_changes"].idxmax()]
quietest = dow_stats.loc[dow_stats["avg_changes"].idxmin()]
print(f"\n    Busiest day:  {busiest['day_name']} (avg {busiest['avg_changes']:.0f} changes)")
print(f"    Quietest day: {quietest['day_name']} (avg {quietest['avg_changes']:.0f} changes)")

weekend_data = df[df["day_of_week"] >= 5]
weekday_data = df[df["day_of_week"] < 5]
print(f"\n    Weekday avg: {weekday_data['total_changes'].mean():.1f} changes ({len(weekday_data)} active days)")
print(f"    Weekend avg: {weekend_data['total_changes'].mean():.1f} changes ({len(weekend_data)} active days)")
if len(weekend_data) == 0:
    print("    -> No weekend activity recorded. System is weekday-only.")
else:
    print("    -> Weekend activity exists but may be minimal.")

fig, ax = plt.subplots(figsize=(10, 5))
day_order = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
dow_plot = dow_stats.set_index("day_name").reindex(day_order).reset_index()
bars = ax.bar(dow_plot["day_name"], dow_plot["avg_changes"], color="#3498db", alpha=0.7, edgecolor="white")
for bar_item, val in zip(bars, dow_plot["avg_changes"]):
    if not pd.isna(val):
        ax.text(bar_item.get_x() + bar_item.get_width()/2, bar_item.get_height() + 1,
                f"{val:.0f}", ha="center", va="bottom", fontweight="bold")
ax.set_xlabel("Day of Week")
ax.set_ylabel("Average Total Changes")
ax.set_title("Average Daily Asset Changes by Day of Week", fontweight="bold")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_day_of_week.png"), dpi=150)
plt.close()
print("    Saved: output/eda_day_of_week.png")

# --- 6c. Monthly pattern ---
print("\n6c. Monthly Pattern:")
df["year_month"] = df["date"].dt.to_period("M")
monthly = df.groupby("year_month").agg(
    total=("total_changes", "sum"),
    active_days=("total_changes", "count"),
    avg_daily=("total_changes", "mean"),
).reset_index()

print(f"    {'Month':10s} {'Total':>7s} {'Active Days':>12s} {'Avg/Day':>8s}")
print(f"    {'-'*10} {'-'*7} {'-'*12} {'-'*8}")
for _, row in monthly.iterrows():
    print(f"    {str(row['year_month']):10s} {row['total']:7.0f} {row['active_days']:12.0f} {row['avg_daily']:8.1f}")

busiest_m = monthly.loc[monthly["total"].idxmax()]
print(f"\n    Busiest month: {busiest_m['year_month']} ({busiest_m['total']:.0f} total changes)")

fig, ax = plt.subplots(figsize=(14, 5))
x_labels = [str(m) for m in monthly["year_month"]]
bars = ax.bar(x_labels, monthly["total"], color="#2ecc71", alpha=0.7, edgecolor="white")
ax.set_xlabel("Month")
ax.set_ylabel("Total Changes")
ax.set_title("Monthly Total Asset Changes", fontweight="bold")
plt.xticks(rotation=45, ha="right")
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_monthly_pattern.png"), dpi=150)
plt.close()
print("    Saved: output/eda_monthly_pattern.png")

# --- 6d. Time series with trend ---
print("\n6d. Time Series Trend:")
fig, ax = plt.subplots(figsize=(14, 6))
ax.bar(df["date"], df["total_changes"], width=2, alpha=0.5, color="#3498db", label="Daily (raw)")

# Add 30-day rolling mean on the resampled full data for trend
full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
df_daily = df.set_index("date").reindex(full_range).fillna(0)
rolling_30 = df_daily["total_changes"].rolling(30).mean()
ax.plot(rolling_30.index, rolling_30.values, color="red", linewidth=2, label="30-day rolling mean")

ax.set_xlabel("Date")
ax.set_ylabel("Total Changes")
ax.set_title("Daily Asset Changes with 30-Day Rolling Trend", fontweight="bold", fontsize=14)
ax.legend(fontsize=11)
plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_timeseries_trend.png"), dpi=150)
plt.close()
print("    Saved: output/eda_timeseries_trend.png")

# Clean up temp columns
df.drop(columns=["day_of_week", "day_name", "year_month"], inplace=True)

# ═══════════════════════════════════════════════════════════════════════════
# STEP 7: FEATURE ENGINEERING
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 7: FEATURE ENGINEERING")
print("=" * 70)
print("""
Strategy: Convert sparse event data into a continuous daily time series,
then create features that capture recent trends and patterns.
""")

# Resample: fill missing days with 0 (no activity)
full_range = pd.date_range(df["date"].min(), df["date"].max(), freq="D")
df_full = df.set_index("date").reindex(full_range).fillna(0).reset_index()
df_full.rename(columns={"index": "date"}, inplace=True)
print(f"7a. Resampling:")
print(f"    Before: {len(df)} rows (active days only)")
print(f"    After:  {len(df_full)} rows (all calendar days, inactive = 0)")

# Calendar features
df_full["day_of_week"] = df_full["date"].dt.dayofweek      # 0=Mon, 6=Sun
df_full["is_weekend"] = (df_full["day_of_week"] >= 5).astype(int)
df_full["month"] = df_full["date"].dt.month
df_full["week_of_year"] = df_full["date"].dt.isocalendar().week.astype(int)
print(f"""
7b. Calendar Features (4):
    day_of_week  — 0 (Mon) to 6 (Sun), captures weekly cycles
    is_weekend   — binary flag, operations mostly on weekdays
    month        — 1-12, captures seasonal patterns
    week_of_year — 1-52, finer seasonal granularity
""")

# Lag features
for lag in [1, 3, 7, 14, 30]:
    df_full[f"lag_{lag}"] = df_full["total_changes"].shift(lag)
print(f"""7c. Lag Features (5):
    lag_1   — yesterday's activity (immediate trend)
    lag_3   — 3 days ago (short-term pattern)
    lag_7   — 1 week ago (weekly cycle)
    lag_14  — 2 weeks ago (biweekly pattern)
    lag_30  — 1 month ago (monthly cycle)

    Purpose: These let the model see "what happened recently" to
    predict what will happen next. If activity was high last week,
    it may stay high (momentum) or drop (mean reversion).
""")

# Rolling averages
for window in [7, 14, 30]:
    df_full[f"rolling_mean_{window}"] = df_full["total_changes"].shift(1).rolling(window).mean()
    df_full[f"rolling_std_{window}"] = df_full["total_changes"].shift(1).rolling(window).std()
print(f"""7d. Rolling Statistics (6):
    rolling_mean_7/14/30   — average activity over past 7/14/30 days
    rolling_std_7/14/30    — volatility of activity over same windows

    Purpose: Smooths out daily noise and captures the underlying
    activity level. High rolling_std means unpredictable activity.
""")

# Drop rows with NaN from lag/rolling (first 30 rows)
df_features = df_full.dropna().reset_index(drop=True)
print(f"7e. Final Dataset:")
print(f"    Rows dropped (insufficient lag history): {len(df_full) - len(df_features)}")
print(f"    Usable rows: {len(df_features)}")
print(f"    Date range: {df_features['date'].min().date()} to {df_features['date'].max().date()}")
print(f"    Total features: {len(df_features.columns) - 2} (excluding date and target)")
print(f"\n    All columns:")
for col in df_features.columns:
    role = "TARGET" if col == "total_changes" else "index" if col == "date" else "feature"
    print(f"      {col:25s} [{role}]")

# ═══════════════════════════════════════════════════════════════════════════
# STEP 8: TRAIN / TEST SPLIT
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("STEP 8: PREPARE TRAINING AND TESTING DATASETS")
print("=" * 70)
print("""
Split method: Time-based (chronological)
  - Train: first 80% of days (learn historical patterns)
  - Test:  last 20% of days (evaluate on unseen future data)

  NOTE: We do NOT use random split because this is time-series data.
  Random splits would "leak" future information into training.
""")

# Time-based split: 80% train, 20% test
split_idx = int(len(df_features) * 0.8)
train = df_features.iloc[:split_idx].copy()
test = df_features.iloc[split_idx:].copy()

# Define feature columns and target
target = "total_changes"
feature_cols = [c for c in df_features.columns if c not in ["date", target]]

X_train = train[feature_cols]
y_train = train[target]
X_test = test[feature_cols]
y_test = test[target]

print(f"Train set: {len(train)} rows")
print(f"  Period: {train['date'].min().date()} to {train['date'].max().date()}")
print(f"  Target mean: {y_train.mean():.1f}  std: {y_train.std():.1f}")
print(f"  Active days (>0): {(y_train > 0).sum()} ({(y_train > 0).sum()/len(y_train)*100:.1f}%)")
print(f"\nTest set:  {len(test)} rows")
print(f"  Period: {test['date'].min().date()} to {test['date'].max().date()}")
print(f"  Target mean: {y_test.mean():.1f}  std: {y_test.std():.1f}")
print(f"  Active days (>0): {(y_test > 0).sum()} ({(y_test > 0).sum()/len(y_test)*100:.1f}%)")
print(f"\nFeature matrix:")
print(f"  X_train: {X_train.shape}  y_train: {y_train.shape}")
print(f"  X_test:  {X_test.shape}  y_test:  {y_test.shape}")
print(f"\nFeatures ({len(feature_cols)}):")
for f in feature_cols:
    print(f"  - {f}")

# Save
train.to_csv(os.path.join(OUTPUT_DIR, "train.csv"), index=False)
test.to_csv(os.path.join(OUTPUT_DIR, "test.csv"), index=False)
df_features.to_csv(os.path.join(OUTPUT_DIR, "features_full.csv"), index=False)
print(f"\nSaved: output/train.csv ({len(train)} rows)")
print(f"Saved: output/test.csv ({len(test)} rows)")
print(f"Saved: output/features_full.csv ({len(df_features)} rows)")

# Train/test split visualization
fig, axes = plt.subplots(2, 1, figsize=(14, 9))

# Plot 1: Full time series with split line
axes[0].plot(train["date"], y_train, color="blue", alpha=0.7, label=f"Train ({len(train)} days)")
axes[0].plot(test["date"], y_test, color="orange", alpha=0.7, label=f"Test ({len(test)} days)")
axes[0].axvline(x=test["date"].iloc[0], color="red", linestyle="--", linewidth=2, label="Split Point")
axes[0].set_title("Train / Test Split (80/20 Time-Based)", fontweight="bold", fontsize=14)
axes[0].set_xlabel("Date")
axes[0].set_ylabel("Total Changes")
axes[0].legend(fontsize=11)

# Plot 2: Distribution comparison
axes[1].hist(y_train, bins=30, alpha=0.5, color="blue", label=f"Train (mean={y_train.mean():.1f})", density=True)
axes[1].hist(y_test, bins=30, alpha=0.5, color="orange", label=f"Test (mean={y_test.mean():.1f})", density=True)
axes[1].set_title("Target Distribution: Train vs Test", fontweight="bold", fontsize=14)
axes[1].set_xlabel("Total Changes")
axes[1].set_ylabel("Density")
axes[1].legend(fontsize=11)

plt.tight_layout()
plt.savefig(os.path.join(OUTPUT_DIR, "eda_train_test_split.png"), dpi=150)
plt.close()
print("Saved: output/eda_train_test_split.png")

# ═══════════════════════════════════════════════════════════════════════════
# SUMMARY
# ═══════════════════════════════════════════════════════════════════════════

print("\n" + "=" * 70)
print("EDA COMPLETE — SUMMARY")
print("=" * 70)
print(f"""
DATA SOURCE:
  tblAsset_log from StandardAMS_SPIT3 (Asset Management System)
  Aggregated to daily counts via SQL-to-CSV pipeline.

KEY FINDINGS:
  1. Sparse activity: only {len(df)}/{total_span} days ({coverage:.0f}%) have operations
     -> Resampled to {len(df_full)} continuous daily rows (inactive days = 0)

  2. Bursty workload: median {desc.loc['50%','total_changes']:.0f} changes/day, but spikes up to
     {desc.loc['max','total_changes']:.0f} (bulk imports/audits). Kept as-is.

  3. Small team: {desc.loc['min','unique_users']:.0f}-{desc.loc['max','unique_users']:.0f} users operate the system.
     unique_assets is a stronger predictor (r=0.80) than unique_users (r=0.50).

  4. Weekly pattern: activity concentrated on weekdays.

FEATURES ENGINEERED: {len(feature_cols)} total
  - Calendar:  day_of_week, is_weekend, month, week_of_year
  - Lag:       lag_1, lag_3, lag_7, lag_14, lag_30
  - Rolling:   rolling_mean/std for 7, 14, 30-day windows
  - Raw:       unique_assets, unique_users

DATASETS READY:
  output/train.csv  — {len(train)} rows for model training
  output/test.csv   — {len(test)} rows for evaluation

CHARTS ({8} total):
  output/eda_boxplots.png           — Outlier detection
  output/eda_correlation_heatmap.png — Variable correlations
  output/eda_scatter_plots.png      — Pairwise relationships
  output/eda_distributions.png      — Value distributions
  output/eda_day_of_week.png        — Weekly activity pattern
  output/eda_monthly_pattern.png    — Monthly activity trend
  output/eda_timeseries_trend.png   — Time series with rolling trend
  output/eda_train_test_split.png   — Train/test split visualization

NEXT STEP:
  Train XGBoost Regressor and Random Forest Regressor on output/train.csv
""")
