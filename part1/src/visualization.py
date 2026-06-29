from __future__ import annotations

from pathlib import Path
from typing import Union

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns


def save_visualizations(df: pd.DataFrame, output_dir: Union[str, Path]) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    numeric_cols = [col for col in df.select_dtypes(include=["number"]).columns.tolist() if col not in {"year"}]
    if not numeric_cols:
        return

    target_col = None
    for candidate in ["sellingprice", "price", "mmr", "odometer", "condition"]:
        if candidate in df.columns and pd.api.types.is_numeric_dtype(df[candidate]):
            target_col = candidate
            break
    if target_col is None:
        target_col = numeric_cols[0]

    categorical_col = None
    for candidate in ["transmission", "body", "make", "state"]:
        if candidate in df.columns:
            categorical_col = candidate
            break
    if categorical_col is None:
        categorical_col = df.select_dtypes(exclude=["number"]).columns[0]

    scatter_x_col = None
    for candidate in ["mmr", "odometer", "condition", "year"]:
        if candidate in df.columns and pd.api.types.is_numeric_dtype(df[candidate]):
            scatter_x_col = candidate
            break
    if scatter_x_col is None:
        scatter_x_col = numeric_cols[1] if len(numeric_cols) > 1 else numeric_cols[0]

    target_values = pd.to_numeric(df[target_col], errors="coerce")

    plt.figure(figsize=(8, 4))
    plt.plot(df.index, target_values)
    plt.title("Price Trend by Row Index")
    plt.xlabel("Row Index")
    plt.ylabel("Price")
    plt.tight_layout()
    plt.savefig(output_dir / "line_plot.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    grouped = df.groupby(categorical_col, observed=False)[target_col].mean().dropna()
    grouped.plot.bar()
    plt.title(f"Average {target_col.title()} by {categorical_col.title()}")
    plt.xlabel(categorical_col.title())
    plt.ylabel(f"Average {target_col.title()}")
    plt.tight_layout()
    plt.savefig(output_dir / "bar_chart.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.histplot(df[target_col], bins=20, kde=True)
    plt.title(f"Distribution of {target_col.title()}")
    plt.xlabel(target_col.title())
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(output_dir / "histogram.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.scatterplot(data=df, x=scatter_x_col, y=target_col)
    plt.title(f"{scatter_x_col.title()} vs {target_col.title()}")
    plt.xlabel(scatter_x_col.title())
    plt.ylabel(target_col.title())
    plt.tight_layout()
    plt.savefig(output_dir / "scatter_plot.png")
    plt.close()

    plt.figure(figsize=(8, 4))
    sns.boxplot(data=df, x=categorical_col, y=target_col)
    plt.title(f"{target_col.title()} by {categorical_col.title()}")
    plt.xlabel(categorical_col.title())
    plt.ylabel(target_col.title())
    plt.tight_layout()
    plt.savefig(output_dir / "box_plot.png")
    plt.close()

    numeric_df = df.select_dtypes(include=["number"])
    plt.figure(figsize=(8, 6))
    sns.heatmap(numeric_df.corr(), annot=True, cmap="coolwarm")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(output_dir / "heatmap.png")
    plt.close()
