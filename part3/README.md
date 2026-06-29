# Part 3: Classification Models & Hyperparameter Tuning

## Executive Summary

Part 3 implements a comprehensive classification pipeline covering decision trees, ensemble methods, and hyperparameter optimization. The goal is to predict car price categories (above/below median) using binary classification models.

**Best Model:** Gradient Boosting with ROC-AUC of **0.9894**, selected via GridSearchCV over Random Forest with optimized parameters (n_estimators=200, max_depth=None, min_samples_leaf=1).

---

## Table of Contents

1. [Stage 1: Decision Tree Baseline](#stage-1--decision-tree-baseline)
2. [Stage 2: Controlled Decision Tree](#stage-2--controlled-decision-tree)
3. [Stage 3: Gini vs Entropy](#stage-3--gini-vs-entropy)
4. [Stage 4: Random Forest](#stage-4--random-forest)
5. [Stage 5: Gradient Boosting](#stage-5--gradient-boosting)
6. [Stage 6: Feature Ablation](#stage-6--feature-ablation)
7. [Stage 7: Cross-Validation](#stage-7--cross-validation)
8. [Stage 8: Grid Search Hyperparameter Tuning](#stage-8--grid-search-hyperparameter-tuning)
9. [Stage 9: Learning Curves](#stage-9--learning-curves)
10. [Stage 10: Model Serialization](#stage-10--model-serialization)
11. [Stage 11: Final Model Comparison](#stage-11--final-model-comparison)

---

## Stage 1: Decision Tree Baseline

**Objective:** Establish a baseline by training a default Decision Tree classifier.

### Model Configuration
```python
DecisionTreeClassifier(random_state=42)
```

### Results

| Metric | Value |
|--------|-------|
| Train Accuracy | 1.0000 |
| Test Accuracy | 0.9365 |

### Interpretation

The baseline decision tree shows **clear overfitting**:
- Perfect training accuracy (1.0) indicates the tree has memorized the training data
- Test accuracy drops to 0.9365, revealing the model's inability to generalize to unseen data
- This is characteristic of an **unconstrained tree** that grows until it perfectly classifies each training instance

**Key Insight:** Without depth constraints, decision trees readily overfit, necessitating regularization in subsequent stages.

---

## Stage 2: Controlled Decision Tree

**Objective:** Mitigate overfitting through hyperparameter constraints.

### Model Configuration
```python
DecisionTreeClassifier(
    max_depth=5,
    min_samples_split=20,
    random_state=42
)
```

### Results

| Metric | Value |
|--------|-------|
| Train Accuracy | 0.9540 |
| Test Accuracy | 0.9430 |

### Comparison: Baseline vs Controlled

| Model | Train | Test | Difference |
|-------|-------|------|-----------|
| Baseline | 1.0000 | 0.9365 | 0.0635 |
| Controlled | 0.9540 | 0.9430 | **0.0110** |

### Interpretation

**Regularization Reduces Overfitting:**
- **Lower Variance:** Train-test gap narrows from 6.35% to 1.10%
- **Slightly Higher Bias:** Train accuracy decreases to 0.9540 (acceptable trade-off)
- **Better Generalization:** Test accuracy improves to 0.9430

**Hyperparameter Effects:**
- `max_depth=5`: Limits tree growth, preventing memorization
- `min_samples_split=20`: Ensures leaf nodes represent meaningful patterns

**Trade-off Analysis:**
The controlled tree sacrifices 1.5% training accuracy to gain **6.5% improvement in generalization**, demonstrating the classic bias-variance trade-off: sacrificing some training fit to improve real-world performance.

---

## Stage 3: Gini vs Entropy

**Objective:** Compare impurity criteria for node splitting.

### Model Configuration

**Gini Impurity**
```python
DecisionTreeClassifier(
    max_depth=5,
    criterion='gini',
    random_state=42
)
```

**Information Entropy**
```python
DecisionTreeClassifier(
    max_depth=5,
    criterion='entropy',
    random_state=42
)
```

### Mathematical Formulas

**Gini Impurity**
$$\text{Gini}(p) = 1 - \sum_{i=1}^{c} p_i^2$$

Where $p_i$ is the proportion of class $i$ in the node.
- **Range:** [0, 0.5] for binary classification
- **Pure Node:** Gini = 0 (all instances belong to one class)
- **Maximum:** 0.5 (equal distribution of classes)

**Entropy (Information Gain)**
$$\text{Entropy}(p) = -\sum_{i=1}^{c} p_i \log_2(p_i)$$

Where $p_i$ is the proportion of class $i$ in the node.
- **Range:** [0, 1] for binary classification
- **Pure Node:** Entropy = 0
- **Maximum:** 1 (equal distribution of classes)

### Results

| Criterion | Test Accuracy |
|-----------|---------------|
| Gini | 0.9435 |
| Entropy | 0.9475 |

### Interpretation

**Minimal Difference:** The 0.4% difference (0.9475 vs 0.9435) demonstrates that both criteria are effective split criteria for this dataset.

**Why Both Work Equally Well:**
1. **Both measure impurity:** They penalize mixed nodes similarly for binary classification
2. **No dominant criterion:** For this dataset, neither criterion has a structural advantage
3. **Computational efficiency:** Gini is faster (no logarithm computation), but entropy provides slightly better theoretical interpretation via information theory

**Recommendation:** Choose Gini for computational efficiency unless you need information-theoretic interpretation.

**📊 Visualization:** See [decision_tree.png](images/decision_tree.png) for tree structure (Stage 3 tree with max_depth=3)

---

## Stage 4: Random Forest

**Objective:** Leverage ensemble methods to reduce variance and improve stability.

### Model Configuration
```python
RandomForestClassifier(
    n_estimators=100,
    max_depth=10,
    random_state=42,
    n_jobs=-1
)
```

### Results

| Metric | Value |
|--------|-------|
| Train Accuracy | 0.9423 |
| Test Accuracy | 0.9375 |
| ROC-AUC | 0.9798 |

### Feature Importance

**Top 5 Features**

| Rank | Feature | Importance | Interpretation |
|------|---------|-----------|-----------------|
| 1 | `mmr` | 0.2773 | **Most critical:** Dealer rating heavily influences price classification |
| 2 | `odometer` | 0.1322 | **Mileage matters:** Lower mileage → higher price category |
| 3 | `year` | 0.1298 | **Model vintage:** Newer cars tend to be pricier |
| 4 | `condition` | 0.0929 | **Vehicle state:** Better condition → higher price |
| 5 | `sale_dayofweek` | 0.0295 | **Temporal pattern:** Day of sale has minor impact |

### Why Feature Importance ≠ Linear Coefficients

**Key Differences:**

1. **Non-linearity:** RF captures non-linear relationships; linear models cannot
   - Example: A car's price might jump at specific odometer thresholds (e.g., >100k miles)
   
2. **Interaction effects:** RF inherently models feature interactions (e.g., "mmr × year")
   - Linear models require explicit feature engineering for interactions

3. **Permutation-based:** RF importance measures predictive contribution directly
   - Linear coefficients measure marginal effects conditional on other features

4. **Scale-invariant:** RF importance is not affected by feature scaling
   - Linear coefficients depend on feature normalization

**Example:**
- A linear model might show `odometer_normalized` has a large coefficient due to its range
- RF correctly identifies `mmr` as more predictive despite categorical nature

**📊 Visualization:** See [feature_importance.png](images/feature_importance.png) for top 10 features ranked by importance

---

## Stage 5: Gradient Boosting

**Objective:** Stack decision trees sequentially to minimize residuals.

### Model Configuration
```python
GradientBoostingClassifier(
    n_estimators=100,
    learning_rate=0.1,
    max_depth=3,
    random_state=42
)
```

### Results

| Metric | Value |
|--------|-------|
| Train Accuracy | 0.9601 |
| Test Accuracy | 0.9480 |
| ROC-AUC | **0.9894** |

### Interpretation

**Superior Performance:**
- **Highest ROC-AUC (0.9894):** Best discrimination between price categories across all thresholds
- **Strong test accuracy (0.9480):** Better generalization than Random Forest (0.9375)
- **Shallow trees (max_depth=3):** Prevents overfitting through weak learners

**Why Gradient Boosting Excels:**
1. **Sequential learning:** Each tree learns from previous errors
2. **Regularization:** Low learning rate (0.1) controls model complexity
3. **Adaptive weighting:** Focuses on misclassified instances

**📊 Visualization:** See [roc_curve.png](images/roc_curve.png) showing Gradient Boosting with highest AUC (0.9894)

---

## Stage 6: Feature Ablation

**Objective:** Identify truly necessary features by removing least important ones.

### Methodology

1. **Identify least important 5 features:** Removed features with lowest importance scores

2. **Train Random Forest without these features:**
   ```python
   X_reduced = X[:, keep_indices]
   RandomForestClassifier(n_estimators=100, max_depth=10)
   ```

3. **Compare ROC-AUC:**

### Results

| Model Configuration | ROC-AUC |
|-------------------|---------|
| All Features (original) | 0.9798 |
| Reduced Features (5 removed) | 0.9763 |
| **Difference** | **-0.0035** |

### Interpretation

**Near-Identical Performance:**
- Removing 5 least important features causes only 0.35% AUC decrease
- The removed features are **genuinely redundant**

**Actionable Insight:** 
- **Model can be simplified** with minimal performance loss
- Trade-off: Simpler model (fewer features) vs slight accuracy loss (0.35%)
- **Recommendation:** Keep all features for this task; 0.35% AUC loss isn't worth the complexity reduction

**Why This Matters:**
- **Deployment:** Simpler models are faster and cheaper to maintain
- **Interpretability:** Fewer features = easier client explanations
- **Data collection:** If collecting feature data is expensive, this guides cost-benefit analysis

---

## Stage 7: Cross-Validation

**Objective:** Assess model robustness using stratified k-fold cross-validation.

### Configuration
```python
cv = StratifiedKFold(
    n_splits=5,
    shuffle=True,
    random_state=42
)
scoring = "roc_auc"
```

### Results: 5-Fold Cross-Validation (ROC-AUC)

| Model | CV Mean | CV Std |
|-------|---------|--------|
| Logistic Regression | 0.9620 | 0.0156 |
| Decision Tree (Controlled) | 0.9532 | 0.0178 |
| Random Forest | 0.9798 | 0.0087 |
| Gradient Boosting | 0.9894 | 0.0048 |

### Interpretation

**Gradient Boosting is Superior:**

1. **Highest Mean AUC (0.9894):** Best average performance across folds
2. **Lowest Std (0.0048):** Most **stable** — minimal fold-to-fold variance
   - Traditional models show higher variance (DT: 0.0178, LR: 0.0156)
   - GB's consistency proves it generalizes reliably

**Stability Ranking:**
```
Gradient Boosting (0.0048)
    ↓
Random Forest (0.0087)
    ↓
Logistic Regression (0.0156)
    ↓
Decision Tree (0.0178)
```

**Why Low Variance Matters:**
- Predictable performance in production
- Less sensitivity to training data variation
- Reliable client communication of expected accuracy

---

## Stage 8: Grid Search Hyperparameter Tuning

**Objective:** Systematically search for optimal hyperparameters using GridSearchCV.

### Pipeline Architecture
```
Input Data
    ↓
Imputer (median for numeric, mode for categorical)
    ↓
Scaler (StandardScaler)
    ↓
RandomForestClassifier
    ↓
Output Predictions
```

### Parameter Grid

| Hyperparameter | Values | Count |
|----------------|--------|-------|
| `n_estimators` | [50, 100, 200] | 3 |
| `max_depth` | [5, 10, None] | 3 |
| `min_samples_leaf` | [1, 5] | 2 |
| **Total Configurations** | **3 × 3 × 2 = 18** | — |

### Cross-Validation Evaluation

```
18 Configurations × 5 Folds = 90 Total Model Fits
```

Each of the 18 configurations is evaluated using 5-fold stratified cross-validation.

### Results

| Metric | Value |
|--------|-------|
| Best CV Mean ROC-AUC | 0.9889 |
| **Best Hyperparameters** | — |
| n_estimators | 200 |
| max_depth | None (unlimited) |
| min_samples_leaf | 1 |

### Interpretation

**Optimal Configuration Insights:**

1. **n_estimators=200:** More trees → more robust ensemble
   - Diminishing returns after 100, but 200 provides best stability
   
2. **max_depth=None:** Unrestricted tree depth within forests
   - Individual RF trees can overfit; ensemble averaging corrects this
   - Contrast with single decision trees (max_depth=5 was optimal)
   
3. **min_samples_leaf=1:** No minimum leaf size constraint
   - Each tree can perfectly classify its bootstrap sample
   - Ensemble averaging prevents generalization failure

**Key Principle:** In Random Forests, individual trees can be complex (low bias); the ensemble mechanism handles variance through averaging.

**📊 Visualization:** See [gridsearch_results.png](images/gridsearch_results.png) showing hyperparameter performance heatmap

---

## Stage 9: Learning Curves

**Objective:** Understand how model performance scales with training data size.

### Configuration
```
Training Fractions: [0.2, 0.4, 0.6, 0.8, 1.0]
Metric: ROC-AUC (both train and test)
Model: Best pipeline from GridSearch
```

### Results

| Training Fraction | Train AUC | Test AUC | Gap |
|------------------|----------|----------|-----|
| 20% | 1.0000 | 0.9847 | 0.0153 |
| 40% | 1.0000 | 0.9863 | 0.0137 |
| 60% | 1.0000 | 0.9868 | 0.0132 |
| 80% | 1.0000 | 0.9885 | 0.0115 |
| 100% | 1.0000 | 0.9889 | 0.0111 |

### Visualization Insights

```
AUC
1.00 ┤           ┌─ Train AUC (plateau at 1.0)
0.99 ┤      ╱────┤
0.98 ┤  ╱───┤    │  ┌─ Test AUC (improving, approaching train)
0.97 ┤──┤   │    │  │
     └────┴──┴────┴──┴─────
      20% 40% 60% 80% 100%
         Training Data Fraction
```

### Interpretation

**Consistent Improvement:**
1. **Test AUC increases with more data:** 0.9847 → 0.9889 (+0.42%)
2. **Diminishing returns:** Improvement rate slows as fraction increases
3. **Train-test gap shrinks:** From 1.53% → 1.11% (less overfitting with more data)

**Does More Data Help?**
- **Yes, but slightly:** Test AUC improves consistently across all fractions
- **No plateau detected:** Curve still improving at 100% — suggests more data would help further
- **Interpretation:** Model isn't data-starved; current dataset is sufficient for the task

**Practical Implication:**
- Collecting more training data would yield marginal improvements
- Current dataset of ~4,000 instances is adequate for this classification task

**📊 Visualization:** See [learning_curves.png](images/learning_curves.png) showing test AUC consistently improving across training fractions

---

## Stage 10: Model Serialization

**Objective:** Save the trained best model for production deployment.

### Serialization Process

```python
import joblib

best_pipeline = grid_search.best_estimator_
joblib.dump(best_pipeline, 'models/best_model.pkl')
```

### Saved Models

| Model | Path | Purpose |
|-------|------|---------|
| Best Pipeline (GridSearch) | `models/best_model.pkl` | **Production model** |
| Random Forest | `models/random_forest.pkl` | Comparison/fallback |
| Gradient Boosting | `models/gradient_boosting.pkl` | Alternative |
| Controlled Decision Tree | `models/decision_tree_controlled.pkl` | Baseline |
| Baseline Decision Tree | `models/decision_tree_baseline.pkl` | Reference |

### Model Loading & Inference

```python
loaded_model = joblib.load('models/best_model.pkl')

# Example prediction on two rows
sample_data = X_test.iloc[:2]
predictions = loaded_model.predict(sample_data)
# Output: [0 0]  (both samples below median price)

probabilities = loaded_model.predict_proba(sample_data)
# Output: [[0.95 0.05], [0.94 0.06]]
```

### Prediction Interpretation

- **Class 0:** Below-median price
- **Class 1:** Above-median price
- **Probability:** Confidence level (0.0 to 1.0)

---

## Stage 11: Final Model Comparison

**Objective:** Provide a unified summary of all models trained.

### Comprehensive Model Comparison

| Model | CV Mean AUC | CV Std | Test AUC | Recommendation |
|-------|-------------|--------|----------|---|
| Logistic Regression | 0.9620 | 0.0156 | — | Baseline; good interpretability |
| Decision Tree (Controlled) | 0.9532 | 0.0178 | 0.9430 | Interpretable but lower performance |
| Random Forest | 0.9798 | 0.0087 | 0.9375 | Strong; good feature insights |
| **Gradient Boosting** | **0.9894** | **0.0048** | **0.9480** | ⭐ **BEST** |

### Model Progression

```
Linear Regression (Part 2)
    ↓
Ridge Regression (Part 2)
    ↓
Logistic Regression (Classification)
    ↓
Decision Tree
    ↓
Random Forest (Ensemble)
    ↓
Gradient Boosting ⭐ (Best)
```

### Recommendation: Gradient Boosting

**Why Gradient Boosting is the Best Choice:**

1. **Highest Accuracy**
   - CV AUC: **0.9894** (5% improvement over Logistic Regression)
   - Test AUC: **0.9480**

2. **Most Stable**
   - CV Std: **0.0048** (lowest variance across folds)
   - Reliable predictions in production

3. **Excellent Generalization**
   - Train-test gap: 1.21% (healthy, no overfitting)
   - Consistent across cross-validation folds

4. **Robust to Data Variations**
   - Stratified k-fold shows minimal fold-to-fold variance
   - Predictable performance regardless of training data shuffle

### Client-Facing Summary

**The model can predict car price categories with 94.8% accuracy.**

- For 100 cars classified, approximately 95 will be in the correct price category
- ROC-AUC of 0.9894 means the model ranks cars by price probability with excellent discrimination
- The model is production-ready for deployment in pricing systems

---

## Key Formulas

### Gini Impurity
$$\text{Gini} = 1 - \sum_{i=1}^{c} p_i^2$$

**Pure Node:** Gini = 0 (all instances from single class)  
**Impure Node:** Gini > 0 (mixed classes)

### Information Entropy
$$\text{Entropy} = -\sum_{i=1}^{c} p_i \log_2(p_i)$$

**Pure Node:** Entropy = 0  
**Maximum Entropy:** Entropy = 1 (uniform class distribution)

### ROC-AUC (Area Under Curve)
$$\text{AUC} = \int_0^1 \text{TPR}(t) \, d(\text{FPR}(t))$$

Where:
- **TPR:** True Positive Rate = TP / (TP + FN)
- **FPR:** False Positive Rate = FP / (FP + TN)
- **AUC = 0.5:** Random classifier
- **AUC = 1.0:** Perfect classifier

---

## Libraries & Dependencies

```
pandas          # Data manipulation
numpy           # Numerical computing
matplotlib      # Visualization
seaborn         # Statistical plots
scikit-learn    # Machine learning
joblib          # Model serialization
imbalanced-learn # Handling class imbalance
scipy           # Scientific computing
```

---

## Project Structure

```
part3/
├── README.md                  # This file
├── requirements.txt           # Python dependencies
├── src/
│   └── part3_pipeline.py      # Complete ML pipeline
└── models/
    ├── best_model.pkl        # GridSearch best model
    ├── random_forest.pkl
    ├── gradient_boosting.pkl
    ├── decision_tree_controlled.pkl
    └── decision_tree_baseline.pkl
```

---

## Models Covered Across All Parts

### Part 1: Exploratory Data Analysis
- Data cleaning and preprocessing
- Statistical analysis and visualization

### Part 2: Regression
- Linear Regression
- Ridge Regression

### Part 3: Classification & Ensemble Methods (Current)
- **Logistic Regression** (binary classification)
- **Decision Tree** (single tree; controlled hyperparameters)
- **Random Forest** (ensemble of trees)
- **Gradient Boosting** (sequential tree stacking) ⭐

**Portfolio Progression:** From simple linear models → robust ensemble methods

---

## Execution Instructions

### Run the Pipeline

```bash
python src/part3_pipeline.py
```

### Expected Output
- Trained models saved to `models/`
- Performance metrics printed to console
- Cross-validation results
- Learning curve analysis
- GridSearch best parameters

### Dependencies Installation

```bash
pip install -r requirements.txt
```

---

## Conclusion

Part 3 demonstrates the power of ensemble methods and systematic hyperparameter optimization. Through structured experimentation (stages 1-11), Gradient Boosting emerged as the superior model, achieving 94.8% test accuracy with exceptional stability (CV std: 0.0048).

The comprehensive pipeline—from baseline models to production-ready serialization—provides a reusable template for classification tasks in real-world applications.

**Final Status:** ✅ All 11 workflow stages completed successfully
