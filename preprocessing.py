"""
preprocessing.py

Responsible for:
- Loading the dataset
- Cleaning data (missing values, duplicates, invalid values)
- Ensuring correct data types
- Preparing a clean DataFrame that the recommender can use

This module is deliberately kept simple and explainable so it can be
described easily in a college viva.
"""

import os
import pandas as pd

# Recommendation (similarity) features -- categorical attributes only.
# Size, Price and Rating are handled separately (filters / secondary ranking).
CATEGORICAL_FEATURES = ["Category", "Dress_Type", "Color", "Fabric",
                         "Occasion", "Season", "Style"]

REQUIRED_COLUMNS = ["Product_ID", "Product_Name", "Category", "Dress_Type",
                    "Color", "Fabric", "Size", "Occasion", "Season", "Style",
                    "Price", "Rating"]

VALID_RATING_MIN, VALID_RATING_MAX = 0.0, 5.0


def load_dataset(csv_path: str) -> pd.DataFrame:
    """Load the dataset CSV from disk. Raises a clear error if missing."""
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"Dataset not found at '{csv_path}'. "
            f"Run dataset/generate_dataset.py to create it, or check the path."
        )
    df = pd.read_csv(csv_path)

    missing_cols = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    return df


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """
    Clean the raw dataset:
      1. Remove duplicate product rows.
      2. Handle missing values (categorical -> mode, numeric -> median).
      3. Fix invalid values (negative price, out-of-range rating, empty text fields).
      4. Ensure correct data types.
    Returns a clean copy of the DataFrame.
    """
    df = df.copy()

    # --- 1. Remove exact duplicate rows ---
    df = df.drop_duplicates(subset=["Product_ID"], keep="first")
    df = df.drop_duplicates(
        subset=[c for c in REQUIRED_COLUMNS if c != "Product_ID"], keep="first"
    )

    # --- 2. Normalise empty strings to NaN so pandas can detect them as missing ---
    for col in CATEGORICAL_FEATURES + ["Product_Name", "Product_ID", "Size"]:
        df[col] = df[col].replace(r"^\s*$", pd.NA, regex=True)

    # --- 3. Fix data types for numeric columns ---
    df["Price"] = pd.to_numeric(df["Price"], errors="coerce")
    df["Rating"] = pd.to_numeric(df["Rating"], errors="coerce")

    # --- 4. Handle invalid numeric values ---
    # Negative prices are invalid -> treat as missing, then impute.
    df.loc[df["Price"] <= 0, "Price"] = pd.NA
    # Ratings outside [0, 5] are invalid -> treat as missing, then impute.
    df.loc[(df["Rating"] < VALID_RATING_MIN) | (df["Rating"] > VALID_RATING_MAX), "Rating"] = pd.NA

    # --- 5. Impute missing numeric values with median ---
    df["Price"] = df["Price"].fillna(df["Price"].median())
    df["Rating"] = df["Rating"].fillna(round(df["Rating"].median(), 1))

    # --- 6. Impute missing categorical values with column mode (most frequent value) ---
    for col in CATEGORICAL_FEATURES:
        if df[col].isna().any():
            mode_val = df[col].mode(dropna=True)
            fill_val = mode_val.iloc[0] if not mode_val.empty else "Unknown"
            df[col] = df[col].fillna(fill_val)

    # --- 7. Drop rows with no usable Product_ID or Product_Name (cannot be recommended/displayed) ---
    df = df.dropna(subset=["Product_ID", "Product_Name"])

    # --- 8. Handle Size: keep as a comma-separated string of available sizes ---
    df["Size"] = df["Size"].fillna("")
    df["Size"] = df["Size"].apply(lambda s: [x.strip() for x in str(s).split(",") if x.strip()])

    # --- 9. Final type cleanup ---
    df["Price"] = df["Price"].astype(float).round(2)
    df["Rating"] = df["Rating"].astype(float).round(1)
    for col in CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str).str.strip()

    df = df.reset_index(drop=True)
    return df


def get_available_options(df: pd.DataFrame) -> dict:
    """
    Build the filter option lists directly from the cleaned dataset,
    so the frontend never hardcodes categories separately from the data.
    """
    all_sizes = sorted({s for sizes in df["Size"] for s in sizes})
    return {
        "categories": sorted(df["Category"].unique().tolist()),
        "dress_types": sorted(df["Dress_Type"].unique().tolist()),
        "colors": sorted(df["Color"].unique().tolist()),
        "fabrics": sorted(df["Fabric"].unique().tolist()),
        "sizes": all_sizes,
        "occasions": sorted(df["Occasion"].unique().tolist()),
        "seasons": sorted(df["Season"].unique().tolist()),
        "styles": sorted(df["Style"].unique().tolist()),
        "price_min": float(df["Price"].min()),
        "price_max": float(df["Price"].max()),
    }


def load_and_clean(csv_path: str):
    """Convenience wrapper: load then clean the dataset in one call."""
    raw_df = load_dataset(csv_path)
    clean_df = clean_dataset(raw_df)
    return clean_df
