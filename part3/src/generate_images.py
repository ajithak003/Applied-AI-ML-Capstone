"""
Generate visualizations for Part 3 ML Pipeline

Creates:
1. ROC Curve - Model comparison
2. Feature Importance - Random Forest top features
3. Learning Curves - Train/Test AUC across data fractions
4. GridSearch Results - Heatmap of hyperparameter performance
5. Decision Tree Visualization (optional)
"""

from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import sparse
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.metrics import roc_curve, auc, roc_auc_score
from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score, GridSearchCV
from sklearn.tree import plot_tree, DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

# Configuration
ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "part1" / "data" / "processed" / "cleaned_data.csv"
IMAGES_DIR = Path(__file__).resolve().parent.parent / "images"
IMAGES_DIR.mkdir(parents=True, exist_ok=True)

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 7)
plt.rcParams['font.size'] = 11

def load_data():
    """Load and preprocess data."""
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


def preprocess_data(X_train, X_test):
    """Preprocess features."""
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

    return X_train_scaled, X_test_scaled, feature_names


def plot_roc_curves():
    """Plot ROC curves for all models."""
    print("Generating ROC Curves...")
    
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_scaled, X_test_scaled, _ = preprocess_data(X_train, X_test)

    # Train models
    models = {
        "Logistic Regression": LogisticRegression(max_iter=2000, random_state=42),
        "Decision Tree": DecisionTreeClassifier(max_depth=5, min_samples_split=20, random_state=42),
        "Random Forest": RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1),
        "Gradient Boosting": GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42),
    }

    plt.figure(figsize=(10, 8))
    
    for name, model in models.items():
        model.fit(X_train_scaled, y_clf_train)
        y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]
        fpr, tpr, _ = roc_curve(y_clf_test, y_pred_proba)
        roc_auc = auc(fpr, tpr)
        plt.plot(fpr, tpr, linewidth=2.5, label=f'{name} (AUC = {roc_auc:.4f})')

    plt.plot([0, 1], [0, 1], 'k--', linewidth=1.5, label='Random Classifier (AUC = 0.5000)')
    plt.xlabel('False Positive Rate', fontsize=12, fontweight='bold')
    plt.ylabel('True Positive Rate', fontsize=12, fontweight='bold')
    plt.title('ROC Curves: Model Comparison', fontsize=14, fontweight='bold')
    plt.legend(loc='lower right', fontsize=10)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "roc_curve.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: roc_curve.png")
    plt.close()


def plot_feature_importance():
    """Plot top 10 features from Random Forest."""
    print("Generating Feature Importance Plot...")
    
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_scaled, X_test_scaled, feature_names = preprocess_data(X_train, X_test)

    # Train Random Forest
    rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
    rf.fit(X_train_scaled, y_clf_train)

    # Get feature importance
    importance_df = pd.DataFrame({
        "Feature": feature_names,
        "Importance": rf.feature_importances_
    }).sort_values("Importance", ascending=False).head(10)

    plt.figure(figsize=(10, 7))
    bars = plt.barh(importance_df["Feature"], importance_df["Importance"], color='steelblue', edgecolor='black')
    
    # Color the top feature differently
    bars[0].set_color('darkorange')
    
    plt.xlabel('Importance Score', fontsize=12, fontweight='bold')
    plt.ylabel('Feature', fontsize=12, fontweight='bold')
    plt.title('Top 10 Features: Random Forest Feature Importance', fontsize=14, fontweight='bold')
    plt.gca().invert_yaxis()
    
    # Add value labels
    for i, (feature, importance) in enumerate(zip(importance_df["Feature"], importance_df["Importance"])):
        plt.text(importance + 0.005, i, f'{importance:.4f}', va='center', fontsize=9)
    
    plt.grid(True, alpha=0.3, axis='x')
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "feature_importance.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: feature_importance.png")
    plt.close()


def plot_learning_curves():
    """Plot learning curves."""
    print("Generating Learning Curves...")
    
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_scaled, X_test_scaled, _ = preprocess_data(X_train, X_test)

    # Convert sparse matrices to dense for easier slicing
    X_train_scaled = np.asarray(X_train_scaled.todense())
    X_test_scaled = np.asarray(X_test_scaled.todense())

    # Train Random Forest and get predictions for different training fractions
    fractions = [0.2, 0.4, 0.6, 0.8, 1.0]
    train_aucs = []
    test_aucs = []

    for f in fractions:
        m = int(f * X_train_scaled.shape[0])
        X_sub = X_train_scaled[:m]
        y_sub = y_clf_train.iloc[:m]

        rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
        rf.fit(X_sub, y_sub)

        train_pred = rf.predict_proba(X_sub)[:, 1]
        test_pred = rf.predict_proba(X_test_scaled)[:, 1]

        train_auc = roc_auc_score(y_sub, train_pred)
        test_auc = roc_auc_score(y_clf_test, test_pred)

        train_aucs.append(train_auc)
        test_aucs.append(test_auc)

    # Plot
    plt.figure(figsize=(10, 7))
    x_labels = [f'{int(f*100)}%' for f in fractions]
    x_pos = np.arange(len(fractions))

    plt.plot(x_pos, train_aucs, marker='o', linewidth=2.5, markersize=8, label='Train AUC', color='darkblue')
    plt.plot(x_pos, test_aucs, marker='s', linewidth=2.5, markersize=8, label='Test AUC', color='darkred')

    plt.fill_between(x_pos, train_aucs, test_aucs, alpha=0.2, color='gray', label='Train-Test Gap')

    plt.xlabel('Training Data Fraction', fontsize=12, fontweight='bold')
    plt.ylabel('ROC-AUC Score', fontsize=12, fontweight='bold')
    plt.title('Learning Curves: Random Forest', fontsize=14, fontweight='bold')
    plt.xticks(x_pos, x_labels)
    plt.ylim([0.97, 1.01])
    plt.legend(loc='lower right', fontsize=11)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "learning_curves.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: learning_curves.png")
    plt.close()


def plot_gridsearch_results():
    """Plot GridSearch hyperparameter tuning results."""
    print("Generating GridSearch Results Heatmap...")
    
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_scaled, X_test_scaled, _ = preprocess_data(X_train, X_test)
    
    # Convert sparse to dense if needed
    if sparse.issparse(X_train_scaled):
        X_train_scaled = np.asarray(X_train_scaled.todense())

    # Define parameter grid
    param_grid = {
        "n_estimators": [50, 100, 200],
        "max_depth": [5, 10, None],
        "min_samples_leaf": [1, 5],
    }

    # Train GridSearchCV
    rf = RandomForestClassifier(random_state=42, n_jobs=-1)
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    
    grid_search = GridSearchCV(
        rf,
        param_grid,
        cv=cv,
        scoring="roc_auc",
        n_jobs=-1,
        verbose=0
    )
    grid_search.fit(X_train_scaled, y_clf_train)

    # Extract results
    results_df = pd.DataFrame(grid_search.cv_results_)
    
    # Create pivot table for n_estimators vs max_depth (min_samples_leaf=1)
    subset = results_df[
        (results_df['param_min_samples_leaf'] == 1)
    ].copy()
    
    pivot_data = subset.pivot_table(
        values='mean_test_score',
        index='param_max_depth',
        columns='param_n_estimators',
        aggfunc='max'
    )

    # Plot heatmap
    plt.figure(figsize=(10, 7))
    sns.heatmap(
        pivot_data,
        annot=True,
        fmt='.4f',
        cmap='RdYlGn',
        cbar_kws={'label': 'Mean ROC-AUC'},
        linewidths=2,
        linecolor='black',
        vmin=0.98,
        vmax=0.99
    )
    
    plt.xlabel('Number of Estimators', fontsize=12, fontweight='bold')
    plt.ylabel('Max Depth', fontsize=12, fontweight='bold')
    plt.title('GridSearch Hyperparameter Tuning Results\n(min_samples_leaf=1)', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "gridsearch_results.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: gridsearch_results.png")
    plt.close()

    print(f"\nBest Parameters: {grid_search.best_params_}")
    print(f"Best CV Score: {grid_search.best_score_:.4f}")


def plot_decision_tree_visualization():
    """Plot a simplified decision tree for visualization."""
    print("Generating Decision Tree Visualization...")
    
    X, y_reg, y_clf = load_data()
    X_train, X_test, _, _, y_clf_train, y_clf_test = train_test_split(
        X, y_reg, y_clf, test_size=0.2, random_state=42, stratify=y_clf
    )
    X_train_scaled, X_test_scaled, feature_names = preprocess_data(X_train, X_test)

    # Train small decision tree for visualization
    dt = DecisionTreeClassifier(max_depth=3, min_samples_split=20, random_state=42)
    dt.fit(X_train_scaled, y_clf_train)

    # Plot tree
    plt.figure(figsize=(20, 12))
    plot_tree(
        dt,
        feature_names=feature_names,
        class_names=['Below Median', 'Above Median'],
        filled=True,
        fontsize=9,
        rounded=True
    )
    plt.title('Decision Tree Visualization (max_depth=3)', fontsize=16, fontweight='bold', pad=20)
    plt.tight_layout()
    plt.savefig(IMAGES_DIR / "decision_tree.png", dpi=300, bbox_inches='tight')
    print("✓ Saved: decision_tree.png")
    plt.close()


def main():
    """Generate all visualizations."""
    print("\n" + "="*60)
    print("Part 3: Generating Visualizations")
    print("="*60 + "\n")

    try:
        plot_roc_curves()
        plot_feature_importance()
        plot_learning_curves()
        plot_gridsearch_results()
        plot_decision_tree_visualization()
        
        print("\n" + "="*60)
        print("✅ All visualizations generated successfully!")
        print(f"📁 Saved to: {IMAGES_DIR}")
        print("="*60 + "\n")
        
    except Exception as e:
        print(f"\n❌ Error generating visualizations: {e}")
        raise


if __name__ == "__main__":
    main()
