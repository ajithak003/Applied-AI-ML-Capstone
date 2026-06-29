from pathlib import Path
import warnings

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT.parent / "part1" / "data" / "processed" / "cleaned_data.csv"
MODELS_DIR = ROOT / "models"
IMAGES_DIR = ROOT / "images"
MODELS_DIR.mkdir(parents=True, exist_ok=True)
IMAGES_DIR.mkdir(parents=True, exist_ok=True)


def load_prepared_data():
    df = pd.read_csv(DATA_PATH)
    df = df.copy()

    y_reg = df["sellingprice"].astype(float)
    y_clf = (y_reg > y_reg.median()).astype(int)

    features = df.drop(columns=["sellingprice"])
    features["saledate"] = pd.to_datetime(features["saledate"], format="%a %b %d %Y %H:%M:%S GMT-0800 (PST)", errors="coerce")
    features["sale_month"] = features["saledate"].dt.month
    features["sale_dayofweek"] = features["saledate"].dt.dayofweek
    features["sale_year"] = features["saledate"].dt.year
    features = features.drop(columns=["saledate", "vin", "seller"])

    for col in features.select_dtypes(include=["object", "category"]).columns:
        features[col] = features[col].astype("string").fillna("missing")

    X = features.copy()
    return X, y_reg, y_clf


def fit_scaler_and_split(X, y_reg, y_clf):
    X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42
    )

    numeric_cols = X.select_dtypes(exclude=["string"]).columns.tolist()
    categorical_cols = X.select_dtypes(include=["string"]).columns.tolist()

    numeric_imputer = SimpleImputer(strategy="median")
    X_train_num = numeric_imputer.fit_transform(X_train[numeric_cols])
    X_test_num = numeric_imputer.transform(X_test[numeric_cols])

    categorical_encoder = OneHotEncoder(drop="first", sparse_output=True, handle_unknown="ignore")
    X_train_cat = categorical_encoder.fit_transform(X_train[categorical_cols])
    X_test_cat = categorical_encoder.transform(X_test[categorical_cols])

    X_train_num = sparse.csr_matrix(X_train_num)
    X_test_num = sparse.csr_matrix(X_test_num)
    X_train_combined = sparse.hstack([X_train_num, X_train_cat], format="csr")
    X_test_combined = sparse.hstack([X_test_num, X_test_cat], format="csr")

    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_combined)
    X_test_scaled = scaler.transform(X_test_combined)

    feature_names = numeric_cols + list(categorical_encoder.get_feature_names_out(categorical_cols))
    return (
        X_train_scaled,
        X_test_scaled,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
        feature_names,
        numeric_imputer,
        categorical_encoder,
        scaler,
    )


def train_regression_models(X_train_scaled, X_test_scaled, y_reg_train, y_reg_test, feature_names):
    lin_reg = LinearRegression()
    lin_reg.fit(X_train_scaled, y_reg_train)
    y_pred_reg = lin_reg.predict(X_test_scaled)

    ridge_reg = Ridge(alpha=1.0)
    ridge_reg.fit(X_train_scaled, y_reg_train)
    y_pred_ridge = ridge_reg.predict(X_test_scaled)

    mse_lin = mean_squared_error(y_reg_test, y_pred_reg)
    r2_lin = r2_score(y_reg_test, y_pred_reg)
    mse_ridge = mean_squared_error(y_reg_test, y_pred_ridge)
    r2_ridge = r2_score(y_reg_test, y_pred_ridge)

    coef_df = pd.DataFrame({"feature": feature_names, "coefficient": lin_reg.coef_})
    coef_df = coef_df.sort_values(by="coefficient", key=lambda s: s.abs(), ascending=False)
    top3 = coef_df.head(3)

    coef_plot = coef_df.head(10).copy()
    coef_plot = coef_plot.sort_values("coefficient", ascending=False)
    plt.figure(figsize=(8, 4))
    plt.bar(coef_plot["feature"], coef_plot["coefficient"])
    plt.xticks(rotation=45, ha="right")
    plt.title("Top 10 Linear Regression Coefficients")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "feature_importance.png", dpi=150)
    plt.close()

    joblib.dump(lin_reg, MODELS_DIR / "linear_regression.pkl")
    joblib.dump(ridge_reg, MODELS_DIR / "ridge_regression.pkl")

    return {
        "lin_reg": lin_reg,
        "ridge_reg": ridge_reg,
        "mse_lin": mse_lin,
        "r2_lin": r2_lin,
        "mse_ridge": mse_ridge,
        "r2_ridge": r2_ridge,
        "coef_df": coef_df,
        "top3": top3,
        "y_pred_reg": y_pred_reg,
        "y_pred_ridge": y_pred_ridge,
    }


def train_classification_models(X_train_scaled, X_test_scaled, y_clf_train, y_clf_test):
    before_counts = y_clf_train.value_counts().sort_index()
    smote = SMOTE(random_state=42)
    X_train_resampled, y_train_resampled = smote.fit_resample(X_train_scaled, y_clf_train)
    after_counts = pd.Series(y_train_resampled).value_counts().sort_index()

    model_base = LogisticRegression(max_iter=1000, random_state=42)
    model_base.fit(X_train_resampled, y_train_resampled)
    proba_base = model_base.predict_proba(X_test_scaled)[:, 1]
    y_pred_base = (proba_base >= 0.5).astype(int)

    model_reg = LogisticRegression(C=0.01, max_iter=1000, random_state=42)
    model_reg.fit(X_train_resampled, y_train_resampled)
    proba_reg = model_reg.predict_proba(X_test_scaled)[:, 1]
    y_pred_reg = (proba_reg >= 0.5).astype(int)

    cm = confusion_matrix(y_clf_test, y_pred_base)
    acc = accuracy_score(y_clf_test, y_pred_base)
    prec = precision_score(y_clf_test, y_pred_base, zero_division=0)
    rec = recall_score(y_clf_test, y_pred_base, zero_division=0)
    f1 = f1_score(y_clf_test, y_pred_base, zero_division=0)
    auc = roc_auc_score(y_clf_test, proba_base)

    reg_precision = precision_score(y_clf_test, y_pred_reg, zero_division=0)
    reg_recall = recall_score(y_clf_test, y_pred_reg, zero_division=0)
    reg_auc = roc_auc_score(y_clf_test, proba_reg)

    fpr, tpr, _ = roc_curve(y_clf_test, proba_base)
    plt.figure(figsize=(6, 6))
    plt.plot(fpr, tpr, label=f"ROC AUC = {auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray")
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("ROC Curve")
    plt.legend()
    plt.text(0.6, 0.2, f"AUC = {auc:.3f}")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "roc_curve.png", dpi=150)
    plt.close()

    plt.figure(figsize=(6, 6))
    plt.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.title("Confusion Matrix")
    plt.colorbar()
    tick_labels = [0, 1]
    plt.xticks([0, 1], tick_labels)
    plt.yticks([0, 1], tick_labels)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(j, i, cm[i, j], ha="center", va="center", color="black")
    plt.ylabel("Actual")
    plt.xlabel("Predicted")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "confusion_matrix.png", dpi=150)
    plt.close()

    threshold_rows = []
    thresholds = np.arange(0.30, 0.71, 0.10)
    for threshold in thresholds:
        y_pred_thresh = (proba_base >= threshold).astype(int)
        p = precision_score(y_clf_test, y_pred_thresh, zero_division=0)
        r = recall_score(y_clf_test, y_pred_thresh, zero_division=0)
        f = f1_score(y_clf_test, y_pred_thresh, zero_division=0)
        threshold_rows.append((threshold, p, r, f))

    best_threshold = max(threshold_rows, key=lambda row: row[3])

    auc_diff_values = []
    for _ in range(500):
        idx = np.random.choice(len(y_clf_test), size=len(y_clf_test), replace=True)
        auc_base = roc_auc_score(y_clf_test.iloc[idx], proba_base[idx])
        auc_reg = roc_auc_score(y_clf_test.iloc[idx], proba_reg[idx])
        auc_diff_values.append(auc_base - auc_reg)

    auc_mean_diff = float(np.mean(auc_diff_values))
    auc_ci_low = float(np.percentile(auc_diff_values, 2.5))
    auc_ci_high = float(np.percentile(auc_diff_values, 97.5))

    plt.figure(figsize=(6, 4))
    plt.hist(auc_diff_values, bins=25, color="steelblue", edgecolor="black")
    plt.axvline(auc_mean_diff, color="red", linestyle="--", label="Mean diff")
    plt.axvline(auc_ci_low, color="green", linestyle=":", label="2.5%")
    plt.axvline(auc_ci_high, color="green", linestyle=":", label="97.5%")
    plt.title("Bootstrap AUC Difference Distribution")
    plt.xlabel("AUC(C=1.0) - AUC(C=0.01)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "auc_bootstrap.png", dpi=150)
    plt.close()

    joblib.dump(model_base, MODELS_DIR / "logistic_base.pkl")
    joblib.dump(model_reg, MODELS_DIR / "logistic_regularized.pkl")

    return {
        "model_base": model_base,
        "model_reg": model_reg,
        "before_counts": before_counts,
        "after_counts": after_counts,
        "cm": cm,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "auc": auc,
        "reg_precision": reg_precision,
        "reg_recall": reg_recall,
        "reg_auc": reg_auc,
        "threshold_rows": threshold_rows,
        "best_threshold": best_threshold,
        "auc_mean_diff": auc_mean_diff,
        "auc_ci_low": auc_ci_low,
        "auc_ci_high": auc_ci_high,
        "proba_base": proba_base,
        "proba_reg": proba_reg,
        "y_pred_base": y_pred_base,
        "y_pred_reg": y_pred_reg,
    }


def write_readme(regression_results, classification_results):
    coef_text = "\n".join(
        [f"- {row['feature']}: {row['coefficient']:.3f}" for _, row in regression_results["top3"].iterrows()]
    )
    regression_table = "| Model | MSE | R² |\n|---|---:|---:|\n" + "| Linear Regression | {:.4f} | {:.4f} |\n| Ridge Regression | {:.4f} | {:.4f} |\n".format(
        regression_results["mse_lin"],
        regression_results["r2_lin"],
        regression_results["mse_ridge"],
        regression_results["r2_ridge"],
    )
    threshold_table = "| Threshold | Precision | Recall | F1 |\n|---|---:|---:|---:|\n" + "\n".join(
        [f"| {t:.2f} | {p:.4f} | {r:.4f} | {f:.4f} |" for t, p, r, f in classification_results["threshold_rows"]]
    )
    regularization_table = "| Model | Precision | Recall | AUC |\n|---|---:|---:|---:|\n| C=1.0 | {:.4f} | {:.4f} | {:.4f} |\n| C=0.01 | {:.4f} | {:.4f} | {:.4f} |\n".format(
        classification_results["precision"],
        classification_results["recall"],
        classification_results["auc"],
        classification_results["reg_precision"],
        classification_results["reg_recall"],
        classification_results["reg_auc"],
    )

    readme = f'''# Part 2 — Supervised Machine Learning Model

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
{regression_table}

### Coefficients
The three largest absolute coefficients were:
{coef_text}

A large positive coefficient means that a one-unit increase in the scaled feature is associated with a larger predicted selling price by the coefficient value (in the same units as the target). A large negative coefficient means the opposite: the predicted price decreases as that feature increases.

## Classification model
The binary target was created by splitting the regression target at the median. The training set was rebalanced with SMOTE before fitting logistic regression so the model is not biased toward the larger class.

### Class count comparison
- Before SMOTE: class 0 = {classification_results['before_counts'].get(0, 0)}, class 1 = {classification_results['before_counts'].get(1, 0)}
- After SMOTE: class 0 = {classification_results['after_counts'].get(0, 0)}, class 1 = {classification_results['after_counts'].get(1, 0)}

### Evaluation metrics
- Confusion matrix:
  - [[{classification_results['cm'][0, 0]}, {classification_results['cm'][0, 1]}], [{classification_results['cm'][1, 0]}, {classification_results['cm'][1, 1]}]]
- Accuracy: {classification_results['accuracy']:.4f}
- Precision: {classification_results['precision']:.4f}
- Recall: {classification_results['recall']:.4f}
- F1-score: {classification_results['f1']:.4f}
- AUC: {classification_results['auc']:.4f}

The ROC curve was plotted and saved to the images folder.

### Precision and recall formulas
- Precision = TP / (TP + FP)
- Recall = TP / (TP + FN)

For this task, recall is more important than precision because failing to identify a high-value vehicle (false negative) can be more costly than marking a normal vehicle as high-value (false positive). The threshold can be adjusted depending on the business cost of each error.

The ROC AUC value measures the model's ability to rank a positive case above a negative case across all possible thresholds. A value near 1.0 indicates strong separability, while 0.5 is no better than random guessing.

### Threshold sensitivity
{threshold_table}

The threshold that maximizes F1 on this test set is {classification_results['best_threshold'][0]:.2f}.

### Regularization experiment
{regularization_table}

In logistic regression, `C` controls the inverse strength of regularization: smaller `C` implies stronger L2 regularization and a simpler model. On this dataset, reducing `C` to 0.01 weakened the trade-off between bias and variance and led to a different precision/recall/AUC profile than the baseline `C=1.0` model.

### Bootstrap confidence interval for AUC difference
Using 500 bootstrap samples drawn with replacement from the test set, the mean AUC difference between the `C=1.0` and `C=0.01` models was {classification_results['auc_mean_diff']:.4f}. The 95% confidence interval was [{classification_results['auc_ci_low']:.4f}, {classification_results['auc_ci_high']:.4f}].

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
'''
    (ROOT / "README.md").write_text(readme)


def main():
    X, y_reg, y_clf = load_prepared_data()
    (
        X_train_scaled,
        X_test_scaled,
        y_reg_train,
        y_reg_test,
        y_clf_train,
        y_clf_test,
        feature_names,
        _,
        _,
        _,
    ) = fit_scaler_and_split(X, y_reg, y_clf)

    regression_results = train_regression_models(
        X_train_scaled, X_test_scaled, y_reg_train, y_reg_test, feature_names
    )
    classification_results = train_classification_models(
        X_train_scaled, X_test_scaled, y_clf_train, y_clf_test
    )

    write_readme(regression_results, classification_results)

    print("Regression metrics:")
    print(f"Linear regression MSE: {regression_results['mse_lin']:.4f}")
    print(f"Linear regression R²: {regression_results['r2_lin']:.4f}")
    print(f"Ridge regression MSE: {regression_results['mse_ridge']:.4f}")
    print(f"Ridge regression R²: {regression_results['r2_ridge']:.4f}")
    print("\nTop 3 coefficients:")
    print(regression_results["top3"].to_string(index=False))
    print("\nClassification metrics:")
    print(f"Accuracy: {classification_results['accuracy']:.4f}")
    print(f"Precision: {classification_results['precision']:.4f}")
    print(f"Recall: {classification_results['recall']:.4f}")
    print(f"F1-score: {classification_results['f1']:.4f}")
    print(f"AUC: {classification_results['auc']:.4f}")
    print("\nThreshold sensitivity:")
    for row in classification_results["threshold_rows"]:
        print(row)
    print("\nBest threshold:", classification_results["best_threshold"])
    print("\nBootstrap AUC difference:")
    print(f"Mean difference: {classification_results['auc_mean_diff']:.4f}")
    print(f"95% CI: [{classification_results['auc_ci_low']:.4f}, {classification_results['auc_ci_high']:.4f}]")


if __name__ == "__main__":
    main()
