# Part 1 — Data Acquisition, Cleaning, and Exploratory Analysis

This project implements a complete preprocessing pipeline for the car price prediction dataset.

## 1. Introduction
This notebook and supporting scripts load a raw car-price dataset, clean it, inspect missing values and duplicates, analyze distributions, and save a cleaned CSV for later Parts of the project.

## 2. Dataset Description
The workflow expects the raw file at [part1/data/raw/car_price.csv](part1/data/raw/car_price.csv). The cleaned output is saved at [part1/data/processed/cleaned_data.csv](part1/data/processed/cleaned_data.csv).

## 3. Why this Dataset
This dataset is suitable for regression-style analysis because it contains both numeric and categorical information that can explain sale price.

## 4. Data Cleaning
The notebook loads the CSV with pandas, converts numeric-like fields, handles missing values, removes duplicates, and converts repetitive strings to category dtype.

## 5. Missing Values
Null counts and percentages are printed for every column. Numeric columns with a null rate below 20% were filled with the median because median imputation is robust to skewness and less sensitive to extreme values than the mean.

## 6. Duplicate Analysis
Duplicates were checked and removed from the dataset. The number of removed rows is reported in the notebook output.

## 7. Data Type Conversion
The dataset includes numeric-like fields such as year, condition, odometer, mmr, and sellingprice, which were converted to numeric. Repetitive string fields such as make, model, transmission, and body were converted to category type to reduce memory usage.

## 8. Statistics
The notebook prints descriptive statistics and skewness values for numeric columns. The highest skewness was observed for a price-related column, which is expected in a sales dataset with a small number of high-value vehicles.

## 9. Skewness
Positive skew means the distribution has a long right tail and a few very high values pull the mean upward. Negative skew means the opposite. For a skewed column, the median is often a better imputation choice than the mean because it is more resistant to extreme values.

## 10. Outlier Analysis
Two numeric columns were checked using the IQR rule. Outliers were documented and retained rather than removed, since the assignment asked for documentation rather than deletion.

## 11. Visualization Explanation
The notebook writes the following image files:
- [part1/images/line_plot.png](part1/images/line_plot.png)
- [part1/images/bar_chart.png](part1/images/bar_chart.png)
- [part1/images/histogram.png](part1/images/histogram.png)
- [part1/images/scatter_plot.png](part1/images/scatter_plot.png)
- [part1/images/box_plot.png](part1/images/box_plot.png)
- [part1/images/heatmap.png](part1/images/heatmap.png)

These plots help show temporal trends, category-level differences, skewness, relationships between variables, and correlation structure.

## 12. Correlation Analysis
The Pearson correlation matrix is computed and visualized with a heatmap. The notebook identifies the highest absolute correlation pair and discusses whether the relationship is causal or could be explained by other factors.

## 13. Spearman vs Pearson
Spearman correlation is computed and compared with Pearson values. The notebook prints the difference table and highlights the top three pairs with the largest absolute difference.

## 14. Group Aggregation
The notebook computes grouped statistics for a categorical feature and a numeric feature, including mean, standard deviation, and count. It also computes the ratio between the highest and lowest group means to assess predictive signal.

## 15. Final Dataset
The cleaned dataset is saved as [part1/data/processed/cleaned_data.csv](part1/data/processed/cleaned_data.csv) for use in later parts of the project.

## 16. Conclusion
The preprocessing pipeline is now set up for the new car-price dataset and produces cleaned data, summary analysis, plots, and saved artifacts ready for downstream modeling.
