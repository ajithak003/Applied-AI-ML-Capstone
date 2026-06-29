# Part 2 — Supervised Machine Learning Model

## Overview
This part loads the cleaned car-price dataset from Part 1, builds leak-free preprocessing, trains a regression model and a binary classifier, and reports the key evaluation metrics and interpretation.

## Data and label definition
- Regression target: `sellingprice`.
- Classification target: `y_clf = (y_reg > y_reg.median()).astype(int)`.
- The median split creates a balanced binary target with approximately equal class sizes.

## Preprocessing choices
- Categorical columns were one-hot encoded with `pandas.get_dummies(..., drop_first=True)` because the columns such as make, model, body, color, transmission, and state do not have a natural ordering. Label encoding would incorrectly imply a false ordinal relationship.
- A `StandardScaler` was fit only on the training features. Fitting on the full dataset would be data leakage because the scaler would absorb test-set statistics during training and make the evaluation optimistic.
- The raw sale date was converted into month, weekday, and year features. Identifier-like columns such as `vin` and `seller` were excluded to avoid exploding the feature space with near-unique identifiers.

## Regression model
The regression target is the continuous selling price. I trained a plain linear regression and a Ridge regression with `alpha=1.0`.

### Metrics
| Model | MSE | R² |
|---|---:|---:|
| Linear Regression | 4638309.2132 | 0.9628 |
| Ridge Regression | 4637355.3950 | 0.9629 |


### Coefficients
The three largest absolute coefficients were:
- mmr: 10208.315
- state_ca: 856.199
- condition: 645.857

A large positive coefficient means that a one-unit increase in the scaled feature is associated with a larger predicted selling price by the coefficient value (in the same units as the target). A large negative coefficient means the opposite: the predicted price decreases as that feature increases.

## Classification model
The binary target was created by splitting the regression target at the median. The training set was rebalanced with SMOTE before fitting logistic regression so the model is not biased toward the larger class.

### Class count comparison
- Before SMOTE: class 0 = 4021, class 1 = 3980
- After SMOTE: class 0 = 4021, class 1 = 4021

### Evaluation metrics
- Confusion matrix:
  - [[919, 85], [76, 921]]
- Accuracy: 0.9195
- Precision: 0.9155
- Recall: 0.9238
- F1-score: 0.9196
- AUC: 0.9734

The ROC curve was plotted and saved to the images folder.

### Precision and recall formulas
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

For this task, recall is more important than precision because failing to identify a high-value vehicle (false negative) can be more costly than marking a normal vehicle as high-value (false positive). The threshold can be adjusted depending on the business cost of each error.

The ROC AUC value measures the model's ability to rank a positive case above a negative case across all possible thresholds. A value near 1.0 indicates strong separability, while 0.5 is no better than random guessing.

### Threshold sensitivity
| Threshold | Precision | Recall | F1 |
|---|---:|---:|---:|
| 0.30 | 0.8854 | 0.9458 | 0.9146 |
| 0.40 | 0.9049 | 0.9358 | 0.9201 |
| 0.50 | 0.9155 | 0.9238 | 0.9196 |
| 0.60 | 0.9287 | 0.9017 | 0.9150 |
| 0.70 | 0.9439 | 0.8776 | 0.9096 |

The threshold that maximizes F1 on this test set is 0.40.

### Regularization experiment
| Model | Precision | Recall | AUC |
|---|---:|---:|---:|
| C=1.0 | 0.9155 | 0.9238 | 0.9734 |
| C=0.01 | 0.9198 | 0.9208 | 0.9742 |


In logistic regression, `C` controls the inverse strength of regularization: smaller `C` implies stronger L2 regularization and a simpler model. On this dataset, reducing `C` to 0.01 weakened the trade-off between bias and variance and led to a different precision/recall/AUC profile than the baseline `C=1.0` model.

### Bootstrap confidence interval for AUC difference
Using 500 bootstrap samples drawn with replacement from the test set, the mean AUC difference between the `C=1.0` and `C=0.01` models was -0.0008. The 95% confidence interval was [-0.0028, 0.0013].

Because this interval does not include zero, the baseline model's advantage appears consistent across resampled test sets.

## Artifacts
The following files were generated:
- [part2/models/linear_regression.pkl](part2/models/linear_regression.pkl)
- [part2/models/ridge_regression.pkl](part2/models/ridge_regression.pkl)
- [part2/models/logistic_base.pkl](part2/models/logistic_base.pkl)
- [part2/models/logistic_regularized.pkl](part2/models/logistic_regularized.pkl)
- [part2/images/roc_curve.png](part2/images/roc_curve.png)
- [part2/images/confusion_matrix.png](part2/images/confusion_matrix.png)
- [part2/images/auc_bootstrap.png](part2/images/auc_bootstrap.png)
- [part2/images/feature_importance.png](part2/images/feature_importance.png)
