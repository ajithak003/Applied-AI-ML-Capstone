from __future__ import annotations

from typing import Tuple

import pandas as pd


def clean_dataframe(df: pd.DataFrame) -> Tuple[pd.DataFrame, int]:
    """Perform cleaning steps: null handling, duplicates, dtype correction."""
    cleaned = df.copy()

    initial_rows = len(cleaned)

    numeric_like_columns = [
        "year",
        "condition",
        "odometer",
        "mmr",
        "sellingprice",
        "price",
    ]
    for column in numeric_like_columns:
        if column in cleaned.columns:
            cleaned[column] = pd.to_numeric(cleaned[column], errors="coerce")

    numeric_columns = cleaned.select_dtypes(include=["number"]).columns
    for column in numeric_columns:
        if cleaned[column].isnull().mean() < 0.2:
            cleaned[column] = cleaned[column].fillna(cleaned[column].median())

    object_columns = cleaned.select_dtypes(include=["object"]).columns
    for column in object_columns:
        if cleaned[column].isnull().any():
            mode_value = cleaned[column].mode(dropna=True)
            if not mode_value.empty:
                cleaned[column] = cleaned[column].fillna(mode_value.iloc[0])

    cleaned = cleaned.drop_duplicates()
    removed_rows = initial_rows - len(cleaned)

    if "saledate" in cleaned.columns:
        cleaned["saledate"] = pd.to_datetime(cleaned["saledate"], errors="coerce")

    if "sellingprice" in cleaned.columns:
        cleaned["price"] = pd.to_numeric(cleaned["sellingprice"], errors="coerce")
    elif "price" in cleaned.columns:
        cleaned["price"] = pd.to_numeric(cleaned["price"], errors="coerce")

    if "odometer" in cleaned.columns and "mileage" not in cleaned.columns:
        cleaned["mileage"] = cleaned["odometer"]

    for column in ["make", "model", "trim", "body", "transmission", "state", "color", "interior", "seller"]:
        if column in cleaned.columns:
            cleaned[column] = cleaned[column].astype("category")

    return cleaned, removed_rows
