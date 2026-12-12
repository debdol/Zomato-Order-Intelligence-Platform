# Part A: Data Foundation and Statistical Audit

## 1. Cleaning Log
The raw dataset (`data/orders.csv`) was cleaned using the function `clean_orders()` in `src/cleaning.py`. 

| Cleaning Step | Row Count | Missing Cells (Distance, Prep, Load, Weather) |
| :--- | :--- | :--- |
| Raw Data | 12,400 | 1,245 |
| Step 1: Drop exact duplicates | 12,000 | 1,200 |
| Step 2: Standardise strings (city, weather) | 12,000 | 1,440 |
| Step 3: Fix types (dates, order value) | 12,000 | 1,440 |
| Step 4: Remove impossible values (items=0, distance<0) | 11,960 | 1,437 |

*Note: The missing count rises in Step 2 because the text string `"NA"` is correctly converted into a true missing value (`NaN`).*

## 2. Outlier Flags & Imputation
- Outliers were flagged using the IQR method on `order_value_inr`. The fences were calculated **only on the training set** and applied to both.
- Training outliers flagged: 394
- Test outliers flagged: 104
- Imputation was performed using training-set medians for numeric columns and the training-set mode for `weather`. Zero missing values remain in `data/train_imputed.csv` and `data/test_imputed.csv`.

## 3. NumPy Exercise (Versus Pandas)
We merged the imputed training set with `restaurants.csv` and `customers.csv` using `indicator="_merge_restaurant"` and `indicator="_merge_customer"`. Assertions confirmed no `left_only` rows existed.

We computed the percentage of orders above 60 minutes per city and the 5x3 matrix of mean delivery times using both Pandas and pure NumPy (Boolean masks and axis operations). The maximum absolute difference between the NumPy and Pandas results was `0.0000000000`, well within the required `1e-6` tolerance.

**Mean Delivery Time Matrix (Cities x Weather):**
| City | clear | heavy_rain | rain |
| :--- | :--- | :--- | :--- |
| Bengaluru | 51.68 | 65.62 | 57.99 |
| Delhi | 51.39 | 64.71 | 57.21 |
| Hyderabad | 51.42 | 65.84 | 56.65 |
| Mumbai | 51.50 | 64.61 | 58.15 |
| Pune | 51.62 | 67.69 | 57.22 |

## 4. Exploratory Data Analysis
**Skewness:**
- `delivery_time_min` Skewness: 0.7173. After log-transform: -0.0730.
- `order_value_inr` Skewness: 10.5778 (Heavily right-skewed due to extreme baskets). After log-transform: 0.6741.

**Top 3 Correlations with `delivery_time_min`:**
1. `distance_km`: 0.7820 (Longer distance = longer delivery time)
2. `prep_time_min`: 0.3703 (Longer prep time = longer delivery)
3. `rider_load`: 0.1915 (More orders assigned to rider = slight delay)

**Data Quality Dimensions:**
| Dimension | Defect Found | Affected Rows | Cleaning Step Fixing It |
| :--- | :--- | :--- | :--- |
| Accuracy | Impossible items (`0`) and negative distances (`-1.0`) | 40 | Step 4 |
| Completeness | Missing values in distance, prep, load, and `"NA"` weather | 1,245 | Step 2 & Imputation |
| Consistency | Two date formats, city case/spelling variants, `INR 1,240` text | 5,400 | Step 2 & 3 |
| Timeliness | Timestamps outside 2026 window | 0 | Step 3 |

## 5. Hypothesis Tests

### Test 1: Impact of Weather (Clear vs. Rain) on Delivery Time
- **H0:** There is no difference in mean delivery time between clear and rain weather.
- **H1:** There is a difference in mean delivery time.
- **Normality (Shapiro-Wilk):** Both samples yielded p < 0.05, indicating non-normal distributions. Therefore, we used the **Mann-Whitney U test** instead of a T-test.
- **Result:** Stat = 89,128.500, p = 3.996e-15. 
- **Decision:** Reject H0. In business terms, rain significantly delays delivery times compared to clear weather.
- **Type I Error:** Concluding rain affects delivery time when it actually does not.
- **Type II Error:** Concluding rain does not affect delivery time when it actually does.

### Test 2: Delivery Time Across 5 Cities
- **H0:** Mean delivery time is equal across all five cities.
- **H1:** At least one city has a different mean delivery time.
- **Result:** ANOVA Stat = 0.662, p = 6.182e-01.
- **Decision:** Fail to reject H0. In business terms, the city itself does not significantly change the delivery time (the delays are universal across the platform).

### Test 3: Payment Mode vs. Cancellation
- **H0:** Payment mode and cancellation are independent.
- **H1:** Payment mode and cancellation are associated.
- **Result:** Chi-Square Stat = 182.225, p = 2.917e-39.
- **Decision:** Reject H0. In business terms, certain payment modes (like Cash on Delivery) are strongly associated with higher cancellation rates. *Note: This does not prove payment mode causes cancellation, only that they occur together.*

**Observed Frequency Table:**
| Payment Mode | Cancelled=0 | Cancelled=1 |
| :--- | :--- | :--- |
| card | 1841 | 96 |
| cod | 1574 | 247 |
| upi | 4653 | 245 |
| wallet | 874 | 38 |

**Expected Frequency Table:**
| Payment Mode | Cancelled=0 | Cancelled=1 |
| :--- | :--- | :--- |
| card | 1810.27 | 126.73 |
| cod | 1701.86 | 119.14 |
| upi | 4577.54 | 320.46 |
| wallet | 852.33 | 59.67 |

### Test 4: 95% Confidence Interval
- **Mean Delivery Time:** 53.92 minutes
- **95% CI:** [53.62, 54.21]
- **Interpretation:** If we repeated this experiment 100 times, 95 of those times the true population mean of delivery time would fall between 53.62 and 54.21 minutes.