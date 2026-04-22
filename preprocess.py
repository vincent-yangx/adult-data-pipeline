import pandas as pd
import numpy as np
from pathlib import Path

RAW_PATH = Path("data/raw/adult.data")
OUTPUT_PATH = Path("data/processed/adult_processed.csv")

columns = [
    "age",
    "workclass",
    "fnlwgt",
    "education",
    "education_num",
    "marital_status",
    "occupation",
    "relationship",
    "race",
    "sex",
    "capital_gain",
    "capital_loss",
    "hours_per_week",
    "native_country",
    "income"
]

def load_data():
    df = pd.read_csv(
        RAW_PATH,
        header = None,
        names = columns,
        na_values = "?",
        skipinitialspace = True
    )

    return df

def basic_cleaning(df: pd.DataFrame) -> pd.DataFrame:
    df = df.drop_duplicates()
    
    str_cols = df.select_dtypes(include = ["str"]).columns

    for col in str_cols:
        df[col] = df[col].astype("string").str.strip()

    for col in ["workclass", "occupation", "native_country"]:
        df[col] = df[col].fillna("unknown")
    
    df["capital_total"] = df["capital_gain"] - df["capital_loss"]

    df["hour_bucket"] = np.select([df["hours_per_week"] < 35,
            (df["hours_per_week"] >= 35) & (df["hours_per_week"] <= 45),
            df["hours_per_week"] > 45], ["part_time",
            "full_time",
            "over_time"], default = "unknown")
    
    df["high_income_flag"] = np.where(df["income"] == ">50K", 1, 0)

    return df

def main():
    df = load_data()

    print("Raw data shape:", df.shape)
    print("\n Missing values before cleaning:")
    print(df.isna().sum())

    df = basic_cleaning(df)
    print("\n Cleaned data shape:", df.shape)
    print("\n Missing values after cleaning:")
    print(df.isna().sum())

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(OUTPUT_PATH, index = False)
    print(f"\n Cleaned data saved to {OUTPUT_PATH}")

if __name__ == "__main__":
    main()


    