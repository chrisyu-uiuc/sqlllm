# Prediction & Validation Chart Descriptions — Asset Management System Daily Activity Forecasting

## 1. pred_actual_vs_predicted.png — Actual vs Predicted (Both Models)

This figure contains two vertically stacked time-series panels, each covering the test period from 2025-11-08 to 2026-03-17 (130 days). Both panels share the same x-axis (date) and y-axis (total changes, ranging 0 to about 160).

- **Top panel (XGBoost Regressor, MAE=2.38, R²=0.8188)**: The solid black line represents actual daily total changes, while the red dashed line represents XGBoost's predictions. A light red shaded area between the two lines highlights the prediction error on each day. The actual values show a characteristic pattern of sharp spikes (reaching up to ~164 changes) separated by long stretches of zero activity. The XGBoost predictions closely track this pattern — the model correctly predicts zero on quiet days and produces spikes that align well with actual peaks, though it tends to slightly underestimate the magnitude of the largest spikes. For instance, the largest actual spike near 2025-11-14 (~164) is predicted at approximately 120. The tight overlap between the two lines on the majority of days demonstrates strong predictive accuracy.

- **Bottom panel (Random Forest Regressor, MAE=2.73, R²=0.7923)**: Same layout with actual values in black and Random Forest predictions in blue dashed line, with light blue shading for errors. The Random Forest shows a similar overall pattern — it captures the spike timing well and predicts zeros on quiet days. However, compared to XGBoost, the blue prediction line deviates slightly more from the actual black line on active days. The error shading is visibly wider around some of the peaks, indicating larger prediction errors on high-activity days. The peak predictions are sometimes higher or lower than the actual values by a wider margin than XGBoost.

**Comparison**: Both models capture the underlying binary pattern (active vs inactive days) effectively. XGBoost achieves tighter alignment with the actual values, particularly during spike events, which is consistent with its lower MAE (2.38 vs 2.73) and higher R² (0.8188 vs 0.7923).

---

## 2. pred_residuals.png — Residual Analysis (Scatter Plots and Distributions)

This figure is a 2x2 grid of four panels examining prediction errors (residuals = actual - predicted) for both models.

- **Top-left (XGBoost — Residuals vs Predicted)**: A scatter plot with predicted values on the x-axis (0 to ~130) and residuals on the y-axis (-40 to +92). A horizontal black line marks zero (perfect prediction). The vast majority of points cluster tightly around zero at the low predicted-value end (near x=0), representing the many quiet days where both actual and predicted values are zero or near-zero. As predicted values increase, the residuals spread further from zero. The largest positive residual (~92) occurs at a predicted value of ~75, meaning the actual was much higher than predicted. A few negative residuals around -25 to -40 appear at higher predicted values, meaning the model sometimes overpredicts. The overall spread is slightly asymmetric — larger positive residuals than negative ones suggest the model tends to underpredict extreme spikes.

- **Top-right (XGBoost — Residual Distribution)**: A histogram of XGBoost residuals. An extremely tall bar near zero (frequency ~120) dominates the chart, confirming that the overwhelming majority of predictions have near-zero error (the quiet days). Smaller bars are scattered sparsely from about -40 to +92, representing the errors on active days. The distribution is approximately centred around zero (mean = 0.57), indicating minimal systematic bias. The long right tail (up to ~92) reflects the model's tendency to underpredict the most extreme activity spikes.

- **Bottom-left (Random Forest — Residuals vs Predicted)**: Same layout as the top-left but for Random Forest (blue dots). The pattern is similar — tight clustering near zero for quiet days, with increasing scatter at higher predicted values. Compared to XGBoost, the negative residuals extend slightly further (down to about -49), and there are more points scattered below the zero line at higher predicted values, suggesting Random Forest overpredicts more frequently on active days. The largest positive residual (~85) occurs at a predicted value of ~75.

- **Bottom-right (Random Forest — Residual Distribution)**: A histogram of RF residuals showing the same dominant zero-centred bar (~118 frequency). The spread extends from about -49 to +85. The distribution appears very similar to XGBoost's, with a near-zero mean (0.02) and slight asymmetry. The tails are marginally wider than XGBoost's, consistent with the higher MAE.

**Key takeaway**: Both models show low bias (mean residuals near zero) and handle quiet days perfectly. The main errors occur during high-activity spikes, where the models struggle to predict exact magnitudes. XGBoost produces slightly tighter residuals overall.

---

## 3. pred_feature_importance.png — Feature Importance (Both Models)

This figure contains two horizontal bar charts side by side, each listing all 17 features ranked by importance score (from bottom = least important to top = most important).

- **Left panel (XGBoost — Feature Importance)**: A striking visual dominance by `unique_assets`, whose red bar extends to approximately 0.67 (67.2% importance), dwarfing all other features. The second most important feature is `rolling_std_14` at approximately 0.09 (8.8%), followed by `lag_14` at ~0.04 (4.5%), `rolling_std_30` at ~0.04 (4.3%), and `day_of_week` at ~0.03 (3.4%). The remaining 12 features including `rolling_mean_7`, `lag_1`, `week_of_year`, `rolling_mean_14`, `rolling_std_7`, `rolling_mean_30`, `lag_7`, `month`, `lag_3`, `unique_users`, `lag_30`, and `is_weekend` all have very small bars close to zero (each under 3%). XGBoost distributes importance more evenly across secondary features compared to Random Forest, picking up signals from volatility measures (`rolling_std_14`, `rolling_std_30`) and the biweekly lag (`lag_14`).

- **Right panel (Random Forest — Feature Importance)**: An even more extreme concentration on `unique_assets`, whose blue bar extends to approximately 0.91 (91.4% importance). This single feature accounts for over nine-tenths of the model's decision-making. The second most important feature is `unique_users` at ~0.01 (1.0%), followed by `lag_1` at ~0.009, `rolling_std_14` at ~0.009, and `rolling_mean_30` at ~0.009. All remaining features have bars that are barely visible, each contributing less than 1%. Random Forest relies almost entirely on one feature, making it a simpler but potentially less robust model.

**Interpretation**: Both models agree that `unique_assets` is by far the most predictive feature — knowing how many distinct assets are being modified on a given day is the strongest indicator of total change volume. This aligns with the strong correlation (r=0.80) found in the EDA. XGBoost makes better use of secondary features (rolling statistics, lag values), which likely contributes to its superior test performance. The low importance of `is_weekend` and `lag_30` suggests that weekend/month-ago patterns add minimal predictive value.

---

## 4. pred_forecast_30days.png — 30-Day Future Forecast Visualisation

This figure shows a single time-series chart spanning from approximately 2026-01-15 to 2026-04-16, combining the last 60 days of actual historical data with 30 days of forecasted values.

- **Historical section (black solid line with circle markers)**: The left portion of the chart shows actual recorded data. There are two prominent spikes: one around 2026-01-19 reaching approximately 145 changes, and another around 2026-03-11 reaching about 107 changes. Between and around these spikes, the values are consistently zero, reflecting the sparse, bursty nature of the data. A smaller spike appears around 2026-03-17 at about 73 changes.

- **Forecast boundary (grey dotted vertical line)**: A vertical dotted line at 2026-03-17 marks where historical data ends and forecasted values begin.

- **XGBoost forecast (red dashed line with square markers)**: Starting from the forecast boundary, the red line shows a clear weekly cyclical pattern. Values rise during weekdays (peaking on Mondays at ~53 changes) and drop to zero on weekends (Saturdays and Sundays). The weekday pattern shows Monday as the highest (~53), followed by Tuesday (~47), Friday (~37), Thursday (~31), and Wednesday lowest (~25-31). This cycle repeats consistently across all four weeks of the forecast period.

- **Random Forest forecast (blue dashed line with triangle markers)**: The blue line follows the same weekly cycle but at higher magnitudes throughout. Monday peaks reach approximately 60-68 changes, with Friday also elevated at ~67-71. The RF forecast consistently runs 10-20 changes above XGBoost on most weekdays.

- **Weekend shading**: Light grey vertical bands highlight weekend periods (Saturdays and Sundays), where both models correctly predict zero activity — consistent with the EDA finding that no weekend operations were ever recorded.

**Interpretation**: Both models have learned the weekly cycle from the data and produce sensible forecasts. The zero predictions on weekends match the historical pattern exactly. XGBoost predicts more conservatively (total: 825 changes over 30 days), while Random Forest is more aggressive (total: 1,178 changes). The steady repeating cycle suggests both models have converged to a "typical week" pattern, which is reasonable for a 30-day horizon where no specific event information is available. The models cannot predict the irregular burst spikes (like the 145-change day in January) without advance knowledge of planned operations.

---

## 5. pred_model_comparison.png — Side-by-Side Model Comparison

This figure contains three bar charts arranged horizontally under a shared title "Model Comparison: XGBoost vs Random Forest". Each chart compares the two models on a different evaluation metric, with XGBoost in red/coral and Random Forest in blue.

- **Left panel (MAE — Lower = Better)**: Two bars showing Mean Absolute Error. XGBoost's bar reaches 2.38, while Random Forest's bar reaches 2.73. Each value is displayed as bold text above its respective bar. XGBoost has the shorter (better) bar, with an improvement of 0.35 absolute error units (12.9% better). In practical terms, XGBoost predictions are off by approximately 2.4 asset changes per day on average, compared to 2.7 for Random Forest.

- **Middle panel (MSE — Lower = Better)**: Two bars showing Mean Squared Error. XGBoost's bar reaches 115.5, while Random Forest's bar reaches 132.4. XGBoost again has the shorter (better) bar. The MSE difference is more pronounced (16.9 units) because MSE penalises large errors quadratically — this means XGBoost not only has lower average error but particularly fewer large prediction misses on spike days.

- **Right panel (R² Score — Higher = Better)**: Two bars showing R² (coefficient of determination). XGBoost's bar reaches 0.8188, while Random Forest's bar reaches 0.7923. XGBoost has the taller (better) bar. Both scores are above 0.79, meaning both models explain more than 79% of the variance in daily asset changes. XGBoost explains approximately 2.7 percentage points more variance. An R² of 0.82 indicates a strong model fit, especially given the bursty, sparse nature of the underlying data.

**Overall conclusion**: XGBoost Regressor outperforms Random Forest Regressor across all three metrics. It achieves 12.9% lower MAE, 12.8% lower MSE, and 3.3% higher R². The difference is consistent but not dramatic — both models perform reasonably well. XGBoost's advantage likely comes from its gradient boosting mechanism, which iteratively corrects errors from previous trees, making it better at capturing the nuanced patterns in the data compared to Random Forest's independent tree averaging approach.
