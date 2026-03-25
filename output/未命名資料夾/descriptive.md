# EDA Chart Descriptions — Asset Management System Daily Activity Forecasting

## 1. eda_boxplots.png — Outlier Detection (Box Plots, IQR Method)

This figure contains three side-by-side box plots, one for each variable: `total_changes` (blue), `unique_assets` (green), and `unique_users` (red).

- **total_changes**: The box spans from approximately 23 (Q1) to 80 (Q3), with the median line at 51. The whiskers extend down to about 1 and up to about 164. Two outlier points are clearly visible above the upper whisker at 167 (2024-09-20) and 208 (2024-05-07). These represent unusually high-activity days, likely caused by bulk asset imports or major audit operations. The wide interquartile range (IQR = 56) indicates high variability in daily activity levels.

- **unique_assets**: The box spans from about 17 (Q1) to 50 (Q3), with a median of 44. Whiskers extend from 1 to 79. No outliers are detected. The distribution shows that on most active days, between 17 and 50 distinct assets are modified.

- **unique_users**: The box spans from 1 (Q1) to 2 (Q3), with a median of 2. The whisker extends to 3. No outliers are detected. This confirms the system is operated by a very small team of 1 to 3 users, with 2 users being the most common scenario.

**Decision**: All outliers were kept in the dataset. They represent genuine operational spikes rather than data errors, and removing them would discard valuable information about high-activity periods that the forecasting model should learn to predict.

---

## 2. eda_correlation_heatmap.png — Pearson Correlation Heatmap

This figure displays a 3x3 heatmap using a red colour scale (coolwarm palette centred at 0), showing Pearson correlation coefficients between the three variables.

- **total_changes vs unique_assets: r = 0.80** — Strong positive correlation. The darkest off-diagonal cell. This indicates that when more changes occur, more distinct assets are being modified. This is expected because bulk operations (e.g., batch updates to asset records) simultaneously affect many assets.

- **total_changes vs unique_users: r = 0.50** — Moderate positive correlation. A lighter shade of red. Higher activity days tend to involve more users, but the relationship is weaker because even a single user can generate a large number of changes through batch operations.

- **unique_assets vs unique_users: r = 0.68** — Moderate-to-strong positive correlation. When more users are active, more distinct assets tend to be touched, suggesting collaborative work patterns.

- **Diagonal cells: r = 1.00** — Each variable is perfectly correlated with itself, shown in the darkest red.

**Implication for modelling**: `unique_assets` is the strongest predictor of `total_changes`. `unique_users` adds some additional information but is less informative on its own.

---

## 3. eda_scatter_plots.png — Pairwise Scatter Plots

This figure contains two scatter plots side by side.

- **Left panel (Total Changes vs Unique Assets, r = 0.80)**: Blue dots show a clear upward linear trend. Points cluster along a diagonal from bottom-left to top-right. At low unique asset counts (1-10), total changes are also low (1-20). As unique assets increase to 40-60, total changes rise to 40-120. The highest point is at approximately 60 unique assets and 208 total changes. Some scatter exists around the trend, but the positive relationship is visually strong and consistent.

- **Right panel (Total Changes vs Unique Users, r = 0.50)**: Red dots are arranged in three vertical columns at x = 1, 2, and 3 (since unique_users is a discrete integer). At user count = 1, total changes range widely from 1 to about 150. At user count = 2, total changes also spread widely from about 15 to 208, with the highest density between 40 and 90. At user count = 3, there are only a few data points ranging from about 40 to 118. The vertical spread within each column explains the moderate (rather than strong) correlation — knowing the number of users gives some but limited predictive power.

**Key insight**: The number of unique assets modified is a much better predictor of total changes than the number of active users.

---

## 4. eda_distributions.png — Value Distributions (Histograms)

This figure contains two histograms side by side, each with dashed reference lines for mean (red) and median (green).

- **Left panel (Distribution of Daily Total Changes)**: Blue bars show a right-skewed distribution (skewness = 0.89). The tallest bar is the first bin (0-10 range) with about 17 occurrences, representing low-activity days. There is a secondary concentration around the 40-60 range. The mean (57, red dashed line) is pulled to the right of the median (51, green dashed line), confirming positive skew. The tail extends to the right up to 208, with occasional high-activity days. This indicates that most active days have moderate activity, but a few days experience very high volumes.

- **Right panel (Distribution of Daily Unique Assets)**: Green bars show a bimodal distribution. One cluster appears near 1-5 unique assets (about 20 occurrences) representing minimal-activity days. A second, larger cluster appears around 40-50 unique assets (about 15-16 occurrences) representing typical working days. The mean (37, red dashed line) sits between the two modes, while the median (44, green dashed line) sits closer to the higher cluster. This bimodal pattern reflects the binary nature of the system: either very little happens (minor edits) or a full working session occurs (touching many assets).

**Implication**: The right-skewed and bimodal patterns suggest the data has two distinct operational modes — quiet days and active working sessions — which the forecasting model will need to distinguish.

---

## 5. eda_day_of_week.png — Average Daily Asset Changes by Day of Week

This figure is a bar chart with five bars (Monday through Friday), each labelled with its average total changes value. Saturday and Sunday are absent because no weekend activity was recorded in the dataset.

- **Monday**: 53 average changes
- **Tuesday**: 66 average changes (tallest bar — busiest day)
- **Wednesday**: 46 average changes (shortest bar — quietest day)
- **Thursday**: 54 average changes
- **Friday**: 62 average changes (second busiest)

The pattern shows a mid-week dip on Wednesday, with higher activity at the start (Tuesday) and end (Friday) of the work week. Tuesday being the busiest may reflect a pattern where weekend backlogs or Monday planning leads to peak execution on Tuesday. Friday's high activity could represent end-of-week wrap-up or deadline-driven operations.

**Implication**: The `day_of_week` feature will help the model capture this weekly cyclical pattern. The `is_weekend` feature is also important since weekends consistently have zero activity.

---

## 6. eda_monthly_pattern.png — Monthly Total Asset Changes

This figure is a bar chart showing total asset changes aggregated by month (year-month), spanning from 2024-05 to 2026-03. Green bars of varying heights.

Key observations:
- **Highest months**: 2024-05 (~625 total changes) and 2024-09 (~600 total changes) stand out as the two tallest bars. These likely correspond to system initialisation or major audit periods.
- **Lowest months**: 2024-10 (~52) and 2025-02 (~76) have the smallest bars, indicating minimal operational activity.
- **General trend**: Activity was highest during the first few months of the system (2024-05 to 2024-09), dropped during late 2024, and then shows a moderately fluctuating pattern throughout 2025 with periodic spikes (2025-03 at ~226, 2025-07 at ~401, 2025-11 at ~375).
- **Recent months**: 2025-12 (~176), 2026-01 (~149), and 2026-03 (~180) show moderate, relatively stable activity.

**Implication**: There is no strong seasonal cycle, but there are periodic spikes tied to operational events (audits, batch imports). The `month` feature may capture some of these patterns, though event-driven spikes are inherently harder to predict.

---

## 7. eda_timeseries_trend.png — Daily Asset Changes with 30-Day Rolling Trend

This figure overlays two elements on the same chart:
- **Light blue vertical bars**: Raw daily total changes for each of the 680 calendar days. Most days show zero activity (no bar), with intermittent spikes reaching 50-208. The spikes appear as thin tall bars separated by gaps of inactivity.
- **Red line**: 30-day rolling mean, providing a smoothed trend line that stays close to the bottom of the chart (typically between 0 and 20).

Key observations:
- The rolling mean fluctuates between approximately 0 and 20 throughout the entire period, reflecting the fact that most days have zero activity, which pulls the average down.
- Small bumps in the rolling mean correspond to clusters of active days (e.g., around 2024-09 to 2024-11, the rolling mean peaks near 20).
- The raw data bars clearly show the bursty nature of the data: sharp spikes to 100-208 appear suddenly and are followed by extended quiet periods.
- The pattern is relatively stationary — there is no obvious upward or downward long-term trend.

**Implication**: The data is characterised by sporadic bursts rather than smooth trends. Lag features and rolling statistics are critical for the model to detect when the system is in an "active period" versus a "quiet period".

---

## 8. eda_train_test_split.png — Train / Test Split Visualisation

This figure contains two panels stacked vertically.

- **Top panel (Time Series Split)**: A line chart showing the full time series of daily total changes split into two coloured segments. The blue line (Train set: 520 days, from 2024-06-06 to 2025-11-07) occupies the left ~80% of the chart. The orange line (Test set: 130 days, from 2025-11-08 to 2026-03-17) occupies the right ~20%. A vertical red dashed line marks the split point at 2025-11-08. Both segments display the same characteristic pattern of intermittent spikes amid mostly zero-activity days. Notable spikes in the train set reach up to about 150, while the test set includes a prominent spike to approximately 164.

- **Bottom panel (Target Distribution Comparison)**: Two overlapping histograms comparing the density distribution of `total_changes` in the train set (purple) versus the test set (orange). Both distributions are heavily concentrated near zero (the tallest bars are at 0, reaching density ~0.16-0.17). Small, scattered bars appear at higher values (25-175) for both sets. The train set has a mean of 6.7 and the test set has a mean of 6.5, indicating very similar distributions. The close overlap between the two histograms confirms that the time-based split did not introduce significant distribution shift.

**Implication**: The train and test sets have comparable statistical properties (similar means, similar distributions), which is important for valid model evaluation. The time-based split preserves chronological order to prevent data leakage, while still producing a representative test set.
