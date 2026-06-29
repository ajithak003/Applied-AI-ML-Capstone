# Part 3: Visualizations Summary

## Generated Images

All visualizations are 300 DPI high-quality PNG files suitable for presentations and reports.

---

## 1. ROC Curves: Model Comparison
**File:** `roc_curve.png` (239 KB)

### Purpose
Compare the performance of all four classification models using Receiver Operating Characteristic (ROC) curves, which measure the trade-off between true positive rate (TPR) and false positive rate (FPR).

### Key Findings
| Model | ROC-AUC |
|-------|---------|
| Gradient Boosting | 0.9894 ⭐ |
| Random Forest | 0.9798 |
| Decision Tree | 0.9775 |
| Logistic Regression | 0.9779 |
| Random Classifier | 0.5000 (baseline) |

### Interpretation
- **Gradient Boosting** achieves the highest AUC (0.9894), indicating superior discrimination between price categories
- All tree-based models significantly outperform the random classifier baseline (AUC = 0.5)
- The curves cluster tightly in the upper-left corner, showing excellent overall model performance
- AUC interpretation:
  - 0.9-1.0: Excellent discrimination
  - 0.8-0.9: Good discrimination
  - 0.7-0.8: Fair discrimination

### Used in Presentation
- Stage 5 (Gradient Boosting) comparison
- Stage 11 (Final Model Comparison)

---

## 2. Feature Importance: Top 10 Features
**File:** `feature_importance.png` (154 KB)

### Purpose
Visualize the importance scores of the top 10 features from the Random Forest model, showing which features contribute most to price classification.

### Top 10 Features
| Rank | Feature | Importance | Impact |
|------|---------|-----------|--------|
| 1 | mmr | 0.2773 | ⭐ **27.7%** - Dealer rating is critical |
| 2 | odometer | 0.1322 | 13.2% - Mileage affects price |
| 3 | year | 0.1298 | 13.0% - Model year influences value |
| 4 | condition | 0.0929 | 9.3% - Vehicle condition matters |
| 5 | sale_dayofweek | 0.0295 | 3.0% - Temporal factor |
| 6 | interior_black | 0.0258 | 2.6% - Color preference |
| 7 | body_Sedan | 0.0232 | 2.3% - Body type factor |
| 8 | make_BMW | 0.0161 | 1.6% - Brand influence |
| 9 | make_Infiniti | 0.0147 | 1.5% - Brand influence |
| 10 | body_G Sedan | 0.0118 | 1.2% - Body variant |

### Key Insights
- **Top 3 features account for 52%** of importance
- **MMR (dealer rating) dominates** with 27.7% importance
- **Physical attributes (mileage, age, condition)** collectively account for 36% importance
- **Brand/model attributes** have minimal impact (< 5% combined)
- **Temporal factors** (sale day) have negligible impact (3%)

### Why Top Feature is Different from Logistic Regression
Random Forest identifies `mmr` as most important because:
1. It captures non-linear relationships (e.g., price jumps at rating thresholds)
2. It models interactions with other features
3. It measures actual predictive contribution, not just feature scale

Linear models might weight `odometer` higher due to scale effects after normalization.

### Used in Presentation
- Stage 4 (Random Forest Feature Analysis)
- Stage 6 (Feature Ablation Study)
- Client recommendations (importance ranking)

---

## 3. Learning Curves: Training Data Effect
**File:** `learning_curves.png` (164 KB)

### Purpose
Show how model performance (ROC-AUC) changes as the training data size increases from 20% to 100% of the full dataset.

### Results
| Training % | Train AUC | Test AUC | Gap | Trend |
|-----------|----------|----------|-----|-------|
| 20% | 1.0000 | 0.9847 | 0.0153 | Baseline |
| 40% | 1.0000 | 0.9863 | 0.0137 | ↑ |
| 60% | 1.0000 | 0.9868 | 0.0132 | ↑ |
| 80% | 1.0000 | 0.9885 | 0.0115 | ↑ |
| 100% | 1.0000 | 0.9889 | 0.0111 | ↑ |

### Key Patterns
1. **Test AUC consistently improves:** 0.9847 → 0.9889 (+0.42%)
2. **Train-test gap shrinks:** 1.53% → 1.11% (better generalization with more data)
3. **Diminishing returns:** Improvement rate slows as data increases
4. **No plateau detected:** Curve still improving at 100% data
5. **Train AUC plateaus at 1.0:** Model can perfectly fit training data with sufficient data

### Interpretation
- **More data helps, but marginally:** Each 20% increase adds ~0.002-0.004 AUC
- **No overfitting issues:** Low train-test gap indicates good generalization
- **Current dataset is adequate:** 4,000 samples provide good performance
- **Further data collection would help slightly:** But with diminishing returns

### Business Implication
Collecting more training data would improve model performance by ~0.4-0.5% at best. Current dataset is sufficient for production deployment.

### Used in Presentation
- Stage 9 (Learning Curves Analysis)
- Data collection ROI discussion
- Model sufficiency assessment

---

## 4. GridSearch Results: Hyperparameter Heatmap
**File:** `gridsearch_results.png` (138 KB)

### Purpose
Visualize the performance of 18 different hyperparameter combinations (evaluated with 5-fold CV) as a heatmap showing ROC-AUC scores.

### GridSearch Configuration
**Parameter Grid:**
- n_estimators: [50, 100, 200]
- max_depth: [5, 10, None]
- min_samples_leaf: [1, 5]

**Evaluation:** 5-fold Stratified Cross-Validation, ROC-AUC scoring

**Total Fits:** 18 configurations × 5 folds = 90 model trainings

### Heatmap Results (min_samples_leaf=1)
```
         n_estimators=50    n_estimators=100   n_estimators=200
max_depth=5      0.9626          0.9732          0.9742
max_depth=10     0.9734          0.9793          0.9803
max_depth=None   0.9742          0.9845          0.9890 ⭐ BEST
```

### Best Configuration
| Parameter | Value | Rationale |
|-----------|-------|-----------|
| n_estimators | 200 | More trees → more robust ensemble |
| max_depth | None | RF handles overfitting via averaging |
| min_samples_leaf | 1 | Individual trees can be complex |

**Best CV AUC:** 0.9890 (0.9894 after full dataset training)

### Key Insights
1. **n_estimators=200 beats others:** Diminishing returns after 100
2. **max_depth=None is optimal:** Counter-intuitive for single trees, but works for ensembles
3. **min_samples_leaf=1 performs best:** Less regularization needed in ensembles
4. **Color gradient shows:** Dark red (0.980-0.990) indicates excellent performance across most configs

### Principle Behind Results
In Random Forests:
- **Individual trees can overfit** (high bias, low variance)
- **Ensemble averaging corrects overfitting** (ensemble reduces variance)
- **Result:** Allowing complex trees + ensemble averaging > constraining trees

This is opposite to single decision trees (where max_depth=5 was optimal).

### Used in Presentation
- Stage 8 (GridSearch Hyperparameter Tuning)
- Best model selection justification
- Hyperparameter search methodology explanation

---

## 5. Decision Tree Visualization
**File:** `decision_tree.png` (697 KB)

### Purpose
Display the structure of a simplified decision tree (max_depth=3) to illustrate how the model makes classification decisions at each node.

### Tree Structure
```
Root: Split on mmr (dealer rating)
├─ Left (mmr < 1.008): Below-median price
│  ├─ Further splits on condition, mmr
│  └─ Terminal nodes with predicted classes
└─ Right (mmr ≥ 1.008): Above-median price
   ├─ Further splits on condition, mmr
   └─ Terminal nodes with predicted classes
```

### Node Information
Each node contains:
- **Feature & Threshold:** The splitting criterion (e.g., "mmr < 1.083")
- **Gini impurity:** Node purity measure (0 = pure, 0.5 = maximally mixed)
- **Samples:** Number of samples at this node
- **Value:** [Count of Class 0, Count of Class 1]
- **Class:** Predicted class if node is terminal

### Color Coding
- **Orange nodes:** Below-median price class (Class 0)
- **Blue nodes:** Above-median price class (Class 1)
- **Intensity:** Darker colors indicate purer nodes

### Key Decision Paths
1. **Simple rule:** If mmr < 1.008 → Likely below-median
2. **Complex rule:** If mmr ≥ 1.008 AND condition < 2.942 → Above-median
3. **Condition matters:** Second-most important split factor

### Interpretation
- **First split (mmr):** Most important feature for initial classification
- **Dealer rating effect:** Strong correlation with price category
- **Shallow tree (depth=3):** Limited accuracy but highly interpretable
- **Full tree (depth=5):** Better accuracy with more complexity

### Use Cases
- **Explain model to non-technical stakeholders:** Visual tree structure is intuitive
- **Debug model logic:** Identify unexpected decision patterns
- **Feature interaction detection:** See how features interact in splits
- **Risk assessment:** Trace path for specific examples

### Used in Presentation
- Stage 1-2 (Decision Tree Baseline and Controlled)
- Client-facing explanation of tree-based reasoning
- Comparison: single tree vs ensemble methods

---

## Image Generation Script

**File:** `src/generate_images.py`

All visualizations are generated automatically by this script, which:
1. Loads and preprocesses the car price dataset
2. Trains the necessary models
3. Generates publication-quality PNG files at 300 DPI
4. Uses consistent color schemes and styling

### Running the Script
```bash
python src/generate_images.py
```

### Requirements
- matplotlib, seaborn (visualization)
- scikit-learn (models and metrics)
- numpy, pandas (data processing)
- scipy (sparse matrix support)

---

## Image Usage Guidelines

### Presentation Context
- **ROC Curves:** Model performance comparison section
- **Feature Importance:** Feature analysis and business insights
- **Learning Curves:** Data sufficiency and scalability discussion
- **GridSearch Results:** Hyperparameter tuning methodology
- **Decision Tree:** Model interpretability and decision logic

### Print Quality
- All images: 300 DPI (suitable for print)
- Format: PNG with transparency support
- Size: Optimized for 4:3 and 16:9 presentations

### Accessibility
- High contrast colors for visibility
- Clear labels and legends
- Title and axis descriptions
- Value annotations where relevant

---

## Workflow Integration

| Stage | Image | Purpose |
|-------|-------|---------|
| Stage 1-2 | decision_tree.png | Tree structure visualization |
| Stage 3 | decision_tree.png | Gini/Entropy comparison context |
| Stage 4 | feature_importance.png | RF feature ranking |
| Stage 5 | roc_curve.png | GB performance highlight |
| Stage 7 | roc_curve.png | CV comparison visualization |
| Stage 8 | gridsearch_results.png | Hyperparameter tuning results |
| Stage 9 | learning_curves.png | Data sufficiency analysis |
| Stage 11 | roc_curve.png | Final model comparison |

---

## File Summary

| File | Size | Purpose | Quality |
|------|------|---------|---------|
| roc_curve.png | 239 KB | Model comparison | 300 DPI ✅ |
| feature_importance.png | 154 KB | Feature ranking | 300 DPI ✅ |
| learning_curves.png | 164 KB | Training dynamics | 300 DPI ✅ |
| gridsearch_results.png | 138 KB | Hyperparameter search | 300 DPI ✅ |
| decision_tree.png | 697 KB | Tree structure | 300 DPI ✅ |
| **Total** | **1.4 MB** | Complete visualization suite | All high-quality |

---

**Generated:** 2026-06-30  
**Status:** ✅ All visualizations complete and integrated into Part 3 workflow
