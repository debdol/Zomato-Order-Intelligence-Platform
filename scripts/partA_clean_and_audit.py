import pandas as pd
import sys
import os

# This line tells Python to look in the main folder so it can find the "src" folder
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
from src.cleaning import clean_orders, split_data, flag_outliers, impute_train_test

def main():
    print("--- Running Part A Data Cleaning ---")
    
    # 1. Load raw data
    print("Loading raw data...")
    raw_df = pd.read_csv("data/orders.csv", keep_default_na=False, na_values=[""])
    
    # 2. Clean the data
    cleaned_df, log = clean_orders(raw_df)
    print("\nCleaning Log (Step | Rows | Missing Cells):")
    for step, rows, missing in log:
        print(f"{step} | Rows={rows} | Missing={missing}")
    print(f"\nCleaned rows count: {len(cleaned_df)}")  # Must be 11960
    
    # 3. Split the data
    print("\nSplitting into Train and Test...")
    train, test = split_data(cleaned_df)
    print(f"Train rows: {len(train)} | Test rows: {len(test)}")
    
    # 4. Flag Outliers (Calculates fences on train, applies to both)
    print("\nFlagging outliers...")
    train, test = flag_outliers(train, test)
    
    # 5. Save train.csv and test.csv (Keep missing values for Part B)
    print("\nSaving train.csv and test.csv (with missing values)...")
    train.to_csv("data/train.csv", index=False)
    test.to_csv("data/test.csv", index=False)
    
    # 6. Impute missing values
    print("\nImputing missing values...")
    train_imp, test_imp = impute_train_test(train, test)
    print("Imputation successful! Zero missing values.")
    
    # 7. Save train_imputed.csv and test_imputed.csv
    print("\nSaving train_imputed.csv and test_imputed.csv...")
    train_imp.to_csv("data/train_imputed.csv", index=False)
    test_imp.to_csv("data/test_imputed.csv", index=False)
    
    print("\nPart A core processing complete!")

if __name__ == "__main__":
    main()