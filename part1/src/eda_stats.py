from __future__ import annotations

import pandas as pd


def null_summary(df: pd.DataFrame) -> pd.DataFrame:
    null_count = df.isnull().sum()
    null_percentage = (null_count / df.shape[0]) * 100
    return pd.DataFrame({"null_count": null_count, "null_percentage": null_percentage})


def skewness_summary(df: pd.DataFrame) -> pd.Series:
    numeric_columns = df.select_dtypes(include=["number"]).columns
    return df[numeric_columns].skew()


def describe_numeric(df: pd.DataFrame) -> pd.DataFrame:
    numeric_columns = df.select_dtypes(include=["number"]).columns
    return df[numeric_columns].describe()
