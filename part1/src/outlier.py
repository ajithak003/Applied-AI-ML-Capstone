from __future__ import annotations

import pandas as pd


def iqr_outlier_counts(df: pd.DataFrame, columns: list[str]) -> dict[str, tuple[int, float, float, float, float]]:
    result = {}
    for column in columns:
        q1 = df[column].quantile(0.25)
        q3 = df[column].quantile(0.75)
        iqr = q3 - q1
        lower_bound = q1 - 1.5 * iqr
        upper_bound = q3 + 1.5 * iqr
        outlier_mask = (df[column] < lower_bound) | (df[column] > upper_bound)
        result[column] = (int(outlier_mask.sum()), q1, q3, lower_bound, upper_bound)
    return result
