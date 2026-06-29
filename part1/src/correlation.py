from __future__ import annotations

import pandas as pd


def correlation_summary(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    pearson = df.corr()
    spearman = df.corr(method="spearman")
    diff = (spearman - pearson).abs()
    return pearson, spearman, diff
