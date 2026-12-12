import pandas as pd
import numpy as np
from scipy import stats

def run_merge_and_numpy_checks():
    print("\n--- Running Task 5 & 6: Merge, Pandas, NumPy & Assertions ---")
    # 1. Load imputed train data
    train_imp = pd.read_csv("data/train_imputed.csv")
    restaurants = pd.read_csv("data/restaurants.csv")
    customers = pd.read_csv("data/customers.csv")
    
    # 2. Drop customers.city to avoid duplicate city column
    customers = customers.drop(columns=["city"])
    
    # 3. Merge with indicators
    merged = train_imp.merge(restaurants, on="restaurant_id", how="left", indicator="_merge_restaurant")
    merged = merged.merge(customers, on="customer_id", how="left", indicator="_merge_customer")
    
    # 4. Assert no unmatched rows
    assert (merged["_merge_restaurant"] != "left_only").all(), "Restaurant merge failed!"
    assert (merged["_merge_customer"] != "left_only").all(), "Customer merge failed!"
    print("Merge successful. No unmatched rows.")
    
    # 5. Pandas Table (a): Mean delivery, count, cancel rate by city & weather
    print("\nPandas Groupby: Mean Delivery Time by City & Weather")
    print(merged.groupby(["city", "weather"])["delivery_time_min"].agg(["mean", "count"]).round(2).head(10))
    
    # 6. Pandas Table (b): % of orders > 60 mins by city
    pct_above_60 = merged.groupby("city")["delivery_time_min"].apply(lambda x: (x > 60).mean() * 100)
    print("\nPandas: % of orders > 60 mins by city:")
    print(pct_above_60)
    
    # 7. NumPy Exercise
    delivery = merged["delivery_time_min"].values
    cities = merged["city"].values
    weather = merged["weather"].values
    unique_cities = np.unique(cities)
    unique_weather = ["clear", "heavy_rain", "rain"]
    
    # NumPy (a) % > 60
    numpy_pct = []
    for c in unique_cities:
        mask = (cities == c)
        numpy_pct.append(np.mean(delivery[mask] > 60) * 100)
    numpy_pct = np.array(numpy_pct)
    
    # Assert NumPy == Pandas (Task 6 requirement)
    diff_pct = np.max(np.abs(numpy_pct - pct_above_60.values))
    print(f"\nMax absolute diff for % > 60: {diff_pct:.10f}")
    assert diff_pct < 1e-6, "NumPy and Pandas % > 60 mismatch!"
    
    # NumPy (b) 5x3 Matrix
    matrix = np.zeros((len(unique_cities), len(unique_weather)))
    for i, c in enumerate(unique_cities):
        for j, w in enumerate(unique_weather):
            mask = (cities == c) & (weather == w)
            matrix[i, j] = np.mean(delivery[mask])
            
    # Assert NumPy == Pandas for matrix
    pandas_matrix = merged.groupby(["city", "weather"])["delivery_time_min"].mean().unstack()
    # Reorder pandas matrix columns to match unique_weather
    pandas_matrix = pandas_matrix[unique_weather].values
    diff_matrix = np.max(np.abs(matrix - pandas_matrix))
    print(f"Max absolute diff for Mean Matrix: {diff_matrix:.10f}")
    assert diff_matrix < 1e-6, "NumPy and Pandas Matrix mismatch!"

def run_eda_and_tests():
    print("\n--- Running Task 7 & 8: EDA and Hypothesis Tests ---")
    df = pd.read_csv("data/train_imputed.csv")
    
    # Skewness
    print("\nSkewness:")
    print(f"delivery_time_min: {df['delivery_time_min'].skew():.4f}")
    print(f"delivery_time_min log: {np.log1p(df['delivery_time_min']).skew():.4f}")
    print(f"order_value_inr: {df['order_value_inr'].skew():.4f}")
    print(f"order_value_inr log: {np.log1p(df['order_value_inr']).skew():.4f}")
    
    # Correlations
    print("\nTop 3 Correlations with delivery_time_min:")
    corrs = df[["distance_km", "prep_time_min", "rider_load", "items", "order_value_inr"]].corrwith(df["delivery_time_min"]).sort_values(ascending=False)
    print(corrs.head(4).round(4)) # Top 3 plus the target itself
    
    # Test 1: Shapiro + Mann-Whitney
    clear_sample = df[df["weather"] == "clear"]["delivery_time_min"].sample(500, random_state=42)
    rain_sample = df[df["weather"] == "rain"]["delivery_time_min"].sample(500, random_state=42)
    _, p_clear = stats.shapiro(clear_sample)
    _, p_rain = stats.shapiro(rain_sample)
    stat, p = stats.mannwhitneyu(clear_sample, rain_sample)
    print(f"\nTest 1 (Weather): Mann-Whitney Stat={stat:.3f}, p={p:.3e}")

    # Test 2: ANOVA
    city_groups = [group["delivery_time_min"].values for name, group in df.groupby("city")]
    stat, p = stats.f_oneway(*city_groups)
    print(f"Test 2 (Cities): ANOVA Stat={stat:.3f}, p={p:.3e}")
    
    # Test 3: Chi-Square
    contingency_table = pd.crosstab(df["payment_mode"], df["cancelled"])
    stat, p, dof, expected = stats.chi2_contingency(contingency_table)
    print(f"Test 3 (Chi-Square): Stat={stat:.3f}, p={p:.3e}")
    print("\nObserved Table:")
    print(contingency_table)
    print("\nExpected Table:")
    print(pd.DataFrame(expected, index=contingency_table.index, columns=contingency_table.columns).round(2))
    
    # Test 4: 95% CI
    mean = df["delivery_time_min"].mean()
    std = df["delivery_time_min"].std()
    margin = 1.96 * (std / np.sqrt(len(df)))
    print(f"\nTest 4 (95% CI): Mean={mean:.2f}, CI=[{mean-margin:.2f}, {mean+margin:.2f}]")

if __name__ == "__main__":
    run_merge_and_numpy_checks()
    run_eda_and_tests()