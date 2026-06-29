from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, GridSearchCV, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "part1" / "data" / "processed" / "cleaned_data.csv"
OUTPUT_DIR = ROOT / "part3"
MODELS_DIR = OUTPUT_DIR / "models"
MODELS_DIR.mkdir(parents=True, exist_ok=True)


def load_data():
    df = pd.read_csv(DATA_PATH)

    y_reg = df["sellingprice"].astype(float)
    y_clf = (y_reg > y_reg.median()).astype(int)

    features = df.drop(columns=["sellingprice"]).copy()
    features["saledate"] = pd.to_datetime(
        features["saledate"], format="%a %b %d %Y %H:%M:%S GMT-0800 (PST)", errors="coerce"
    )
    features["sale_month"] = features["saledate"].dt.month
    features["sale_dayofweek"] = features["saledate"].dt.dayofweek
    features["sale_year"] = features["saledate"].dt.year
    features = features.drop(columns=["saledate", "vin", "seller"])

    for col in features.select_dtypes(include=["object", "category"]).columns:
        features[col] = features[col].astype("string").fillna("missing")

    return features, y_reg, y_clf


def train_test_split_data(X, y_reg, y_clf, random_state=42):
    return train_test_split(
        X,
        y_reg,
        y_clf,
        test_size=0.2,
        random_state=random_state,
        stratify=y_clf,
    )


def preprocess_data(X_train, X_test):
    numeric_cols = X_train.select_dtypes(exclude=["string"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["string"]).columns.tolist()

    num_imputer = SimpleImputer(strategy="median")
    X_train_num = num_imputer.fit_transform(X_train[numeric_cols])
    X_test_num = num_imputer.transform(X_test[numeric_cols])

    cat_encoder = OneHotEncoder(drop="first", sparse_output=True, handle_unknown="ignore")
    X_train_cat = cat_encoder.fit_transform(X_train[categorical_cols])
    X_test_cat = cat_encoder.transform(X_test[categorical_cols])

    X_train_num = sparse.csr_matrix(X_train_num)
    X_test_num = sparse.csr_matrix(X_test_num)
    X_train_combined = sparse.hstack([X_train_num, X_train_cat], format="csr")
    X_test_combined = sparse.hstack([X_test_num, X_test_cat], format="csr")

    scaler = StandardScaler(with_mean=False)
    X_train_scaled = scaler.fit_transform(X_train_combined)
    X_test_scaled = scaler.transform(X_test_combined)

    feature_names = numeric_cols + list(cat_encoder.get_feature_names_out(categorical_cols))

    return X_train_scaled, X_test_scaled, feature_names, num_imputer, cat_encoder, scaler


def main():
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split_data(X, y_reg, y_clf)
    X_train_scaled, X_test_scaled, feature_names, num_imputer, cat_encoder, scaler = preprocess_data(X_train, X_test)

    outputs = {}

    # Task 1: Baseline Decision Tree
    dt_baseline = DecisionTreeClassifier(random_state=42)
    dt_baseline.fit(X_train_scaled, y_clf_train)
    train_acc_dt = dt_baseline.score(X_train_scaled, y_clf_train)
    test_acc_dt = dt_baseline.score(X_test_scaled, y_clf_test)
    outputs["dt_baseline_train_acc"] = train_acc_dt
    outputs["dt_baseline_test_acc"] = test_acc_dt

    # Task 2: Controlled Decision Tree
    dt_controlled = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
    dt_controlled.fit(X_train_scaled, y_clf_train)
    train_acc_dt_c = dt_controlled.score(X_train_scaled, y_clf_train)
    test_acc_dt_c = dt_controlled.score(X_test_scaled, y_clf_test)
    outputs["dt_controlled_train_acc"] = train_acc_dt_c
    outputs["dt_controlled_test_acc"] = test_acc_dt_c

    # Task 3: Gini vs Entropy
    dt_gini = DecisionTreeClassifier(max_depth=5, criterion="gini", random_state=42)
    dt_entropy = DecisionTreeClassifier(max_depth=5, criterion="entropy", random_state=42)
    dt_gini.fit(X_train_scaled, y_clf_train)
    dt_entropy.fit(X_train_scaled, y_clf_train)
    test_acc_gini = dt_gini.score(X_test_scaled, y_clf_test)
    test_acc_entropy = dt_entropy.score(X_test_scaled, y_clf_test)
    outputs["dt_gini_test_acc"] = test_acc_gini
    outputs["dt_entropy_test_acc"] = test_acc_entropy

    # Task 4: Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_clf_train)
    train_acc_rf = rf.score(X_train_scaled, y_clf_train)
    test_acc_rf = rf.score(X_test_scaled, y_clf_test)
    proba_rf = rf.predict_proba(X_test_scaled)[:, 1]
    auc_rf = roc_auc_score(y_clf_test, proba_rf)
    outputs["rf_train_acc"] = train_acc_rf
    outputs["rf_test_acc"] = test_acc_rf
    outputs["rf_auc"] = auc_rf

    importance_df = pd.DataFrame({"feature": feature_names, "importance": rf.feature_importances_})
    importance_df = importance_df.sort_values(by="importance", ascending=False).reset_index(drop=True)
    outputs["rf_feature_importance"] = importance_df
    top5 = importance_df.head(5)
    outputs["rf_top5"] = top5

    # Task 4a: Gradient Boosting
    gb = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    gb.fit(X_train_scaled, y_clf_train)
    train_acc_gb = gb.score(X_train_scaled, y_clf_train)
    test_acc_gb = gb.score(X_test_scaled, y_clf_test)
    proba_gb = gb.predict_proba(X_test_scaled)[:, 1]
    auc_gb = roc_auc_score(y_clf_test, proba_gb)
    outputs["gb_train_acc"] = train_acc_gb
    outputs["gb_test_acc"] = test_acc_gb
    outputs["gb_auc"] = auc_gb

    # Task 4b: Feature ablation study
    least5 = importance_df.tail(5)["feature"].tolist()
    least5_indices = [feature_names.index(f) for f in least5]
    keep_indices = [i for i in range(len(feature_names)) if i not in least5_indices]
    X_train_reduced = X_train_scaled[:, keep_indices]
    X_test_reduced = X_test_scaled[:, keep_indices]
    rf_reduced = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf_reduced.fit(X_train_reduced, y_clf_train)
    proba_rf_reduced = rf_reduced.predict_proba(X_test_reduced)[:, 1]
    auc_rf_reduced = roc_auc_score(y_clf_test, proba_rf_reduced)
    outputs["rf_auc_reduced"] = auc_rf_reduced
    outputs["rf_reduced_removed_features"] = least5

    # Task 5: Cross-validated comparison
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    logistic = LogisticRegression(max_iter=2000, random_state=42)
    controlled_dt = DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42)
    rf_cv = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    gb_cv = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)

    cv_scores = {}
    for name, model in [
        ("logistic", logistic),
        ("controlled_dt", controlled_dt),
        ("rf", rf_cv),
        ("gb", gb_cv),
    ]:
        scores = cross_val_score(model, X_train_scaled, y_clf_train, cv=cv, scoring="roc_auc", n_jobs=-1)
        cv_scores[name] = scores
        outputs[f"cv_mean_{name}"] = float(scores.mean())
        outputs[f"cv_std_{name}"] = float(scores.std())

    # Task 6: Hyperparameter tuning with GridSearchCV
    numeric_cols = X_train.select_dtypes(exclude=["string"]).columns.tolist()
    categorical_cols = X_train.select_dtypes(include=["string"]).columns.tolist()
    numeric_transformer = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical_transformer = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="first", sparse_output=True, handle_unknown="ignore"),
    )
    preprocessor = ColumnTransformer(
        [
            ("num", numeric_transformer, numeric_cols),
            ("cat", categorical_transformer, categorical_cols),
        ],
        remainder="drop",
        sparse_threshold=0.0,
    )
    pipeline = make_pipeline(preprocessor, RandomForestClassifier(random_state=42))
    param_grid = {
        "randomforestclassifier__n_estimators": [50, 100, 200],
        "randomforestclassifier__max_depth": [5, 10, None],
        "randomforestclassifier__min_samples_leaf": [1, 5],
    }
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0,
    )
    grid_search.fit(X_train, y_clf_train)
    outputs["grid_best_params"] = grid_search.best_params_
    outputs["grid_best_score"] = float(grid_search.best_score_)
    total_configs = len(param_grid["randomforestclassifier__n_estimators"]) * len(param_grid["randomforestclassifier__max_depth"]) * len(param_grid["randomforestclassifier__min_samples_leaf"])
    outputs["grid_total_models"] = total_configs * 5
    best_pipeline = grid_search.best_estimator_

    # Task 7: Manual learning curve
    learning_curves = []
    for f in [0.2, 0.4, 0.6, 0.8, 1.0]:
        m = int(f * len(X_train))
        X_sub = X_train.iloc[:m].copy()
        y_sub = y_clf_train.iloc[:m].copy()
        best_pipeline.fit(X_sub, y_sub)
        train_pred = best_pipeline.predict_proba(X_sub)[:, 1]
        train_auc = roc_auc_score(y_sub, train_pred)
        test_pred = best_pipeline.predict_proba(X_test)[:, 1]
        test_auc = roc_auc_score(y_clf_test, test_pred)
        learning_curves.append((f, train_auc, test_auc))
    outputs["learning_curves"] = learning_curves

    # Task 8: Serialize best model
    best_model_path = MODELS_DIR / "best_model.pkl"
    joblib.dump(best_pipeline, best_model_path)
    outputs["best_model_path"] = best_model_path

    # Save model artifacts
    joblib.dump(rf, MODELS_DIR / "random_forest.pkl")
    joblib.dump(gb, MODELS_DIR / "gradient_boosting.pkl")
    joblib.dump(dt_controlled, MODELS_DIR / "decision_tree_controlled.pkl")
    joblib.dump(dt_baseline, MODELS_DIR / "decision_tree_baseline.pkl")

    for key, value in outputs.items():
        if key.startswith("cv_") or key.startswith("dt_") or key.startswith("rf_") or key.startswith("gb_") or key.startswith("grid_"):
            pass

    # Print summary
    print("Decision Tree baseline train accuracy:", train_acc_dt)
    print("Decision Tree baseline test accuracy:", test_acc_dt)
    print("Controlled Decision Tree train accuracy:", train_acc_dt_c)
    print("Controlled Decision Tree test accuracy:", test_acc_dt_c)
    print("Gini Decision Tree test accuracy:", test_acc_gini)
    print("Entropy Decision Tree test accuracy:", test_acc_entropy)
    print("Random Forest train accuracy:", train_acc_rf)
    print("Random Forest test accuracy:", test_acc_rf)
    print("Random Forest ROC-AUC:", auc_rf)
    print("Top 5 Random Forest features by importance:\n", top5.to_string(index=False))
    print("Gradient Boosting train accuracy:", train_acc_gb)
    print("Gradient Boosting test accuracy:", test_acc_gb)
    print("Gradient Boosting ROC-AUC:", auc_gb)
    print("Random Forest reduced AUC:", auc_rf_reduced)
    print("GridSearch best params:", grid_search.best_params_)
    print("GridSearch best mean ROC-AUC:", grid_search.best_score_)
    print("Total model configurations evaluated:", outputs["grid_total_models"])
    print("Learning curve results:")
    print("Fraction | Train AUC | Test AUC")
    for row in learning_curves:
        print(f"{row[0]:.1f} | {row[1]:.4f} | {row[2]:.4f}")
    print("Best model saved to:", best_model_path)

    # Reload and predict
    loaded = joblib.load(best_model_path)
    sample_rows = X_test.iloc[:2].copy()
    predictions = loaded.predict(sample_rows)
    print("Reloaded model predictions for two sample rows:", predictions)

    return outputs


if __name__ == "__main__":
    main()
