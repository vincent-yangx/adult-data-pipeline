import pandas as pd
from pathlib import Path

INPUT_PATH = Path("data/processed/adult_processed.csv")
OUTPUT_PATH = Path("outputs/summary.txt")

def main():
    df = pd.read_csv(INPUT_PATH)

    total_rows = len(df)
    total_cols = len (df.columns)

    income_counts = df["income"].value_counts(dropna=False)
    workclass_count = df["workclass"].value_counts(dropna=False).head(10)

    country_summary = (
        df.groupby("native_country").agg(
            count = ("income", "count"),
            avg_age = ("age", "mean"),
            avg_hours = ("hours_per_week", "mean"),
            high_income_rate = ("high_income_flag", "mean")
    )
    .sort_values("count", ascending=False)
    .head(10)
    .reset_index()
    )

    education_summary = (
        df.groupby("education").agg(
            count = ("income", "count"),
            avg_hours = ("hours_per_week", "mean"),
            high_income_rate = ("high_income_flag", "mean")
        )
        .sort_values("count", ascending=False)
        .reset_index()
    )

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    with open(OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(f"Total Rows: {total_rows}\n")
        f.write(f"Total Columns: {total_cols}\n\n")

        f.write("Income Distribution:\n")
        f.write(income_counts.to_string())
        f.write("\n\n")

        f.write("Top 10 Workclass Counts:\n")
        f.write(workclass_count.to_string())
        f.write("\n\n")

        f.write("Top 10 Countries Summary:\n")
        f.write(country_summary.to_string(index=False))
        f.write("\n\n")

        f.write("Education Summary:\n")
        f.write(education_summary.to_string(index=False))

    print(f"Summary statistics saved to {OUTPUT_PATH}")

    country_summary.to_csv("outputs/country_summary.csv", index=False)
    education_summary.to_csv("outputs/education_summary.csv", index=False)

    print("Saving summary tables to outputs/country_summary.csv and outputs/education_summary.csv")

if __name__ == "__main__":
    main()