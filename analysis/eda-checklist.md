# EDA Checklist
## **Step 1: Initial Overview**
**Why:** Before diving in, you need to understand the dataset’s structure, size, and types to avoid wasting time on features that are irrelevant, duplicated, or improperly typed.
1. **Dataset shape & types**
   * Check `df.shape`, `df.dtypes`, `df.info()`
   * **Why:** Knowing number of rows/columns and feature types helps anticipate modeling challenges (sparse data, categorical handling, memory issues).
2. **Basic sanity checks**
   * Detect duplicates: `df.duplicated().sum()`
   * Constant/quasi-constant features
   * **Why:** Duplicates or constant features provide no information and can bias or slow models.
3. **Feature sparsity**
   * Fraction of missing or zero values
   * **Why:** Sparse features may need special handling or removal to improve model performance.

## **Step 2: Missing Values**
**Why:** Missing values can distort statistics, reduce usable data, and break models that can’t handle nulls.
1. Check missing percentages: `df.isnull().sum() / len(df)`
2. Visualize missingness: heatmap or matrix
3. Examine patterns: correlate missing indicators with target
4. **Why:** Determines if missing values are random (MCAR) or informative (MAR/MNAR), guiding imputation or encoding strategy.

## **Step 3: Numeric Feature Exploration**
**Why:** Understanding numeric features’ distributions and ranges helps detect skew, anomalies, and scaling needs that affect model performance.
1. **Summary statistics**
   * Mean, std, min, max, quartiles
   * Skewness & kurtosis
   * **Why:** Highlights outliers, skew, and feature scale differences.
2. **Distribution**
   * Histogram, KDE
   * Boxplots
   * **Why:** Visual inspection catches heavy tails, multimodality, and extreme values.
3. **Outliers**
   * Z-score > 3, IQR method
   * **Why:** Outliers can disproportionately influence models like linear regression or distance-based models.
4. **Transformation check**
   * Log, sqrt, Box-Cox
   * **Why:** Reduces skew, stabilizes variance, improves model assumptions.
5. **Correlation analysis**
   * Pearson (linear), Spearman/Kendall (monotonic)
   * Heatmap visualization
   * **Why:** Detects redundancy, multicollinearity, and potential feature interactions.

## **Step 4: Categorical Feature Exploration**
**Why:** Misunderstanding categorical variables can lead to poor encoding, loss of information, or misleading patterns.
1. Feature type: nominal vs ordinal
   * **Why:** Dictates appropriate encoding methods.
2. Cardinality
   * Count unique values; visualize top categories
   * **Why:** High-cardinality categories may need grouping to prevent overfitting.
3. Distribution
   * Barplots, countplots
   * **Why:** Detects imbalanced categories that could bias models.
4. Target relationship
   * Crosstabs, pivot tables, chi-square test
   * **Why:** Identifies potentially informative features for modeling.
5. Potential encoding strategy
   * One-hot, ordinal, target encoding
   * **Why:** Ensures model interprets categorical features correctly and efficiently.

## **Step 5: Target Analysis**
**Why:** Understanding the target guides model selection, loss function choice, and evaluation strategy.
1. Distribution
   * Histogram, KDE; skewness & kurtosis
   * **Why:** Highly skewed targets may need transformation for regression models.
2. Balance check
   * Classification: class distribution
   * **Why:** Imbalanced targets can bias models; informs resampling or weighting strategies.
3. Transformation check
   * Log, sqrt, Box-Cox
   * **Why:** Stabilizes variance and reduces extreme influence in regression targets.

## **Step 6: Feature-Target Relationships**
**Why:** Helps identify which features are likely predictive and informs feature engineering.
1. Numeric features vs target
   * Scatter plots, correlation
   * **Why:** Detects linear/non-linear trends.
2. Categorical features vs target
   * Boxplots, group statistics, ANOVA/chi-square
   * **Why:** Detects informative categories and potential encoding strategies.
3. Non-linear relationships
   * Mutual information, interactions
   * **Why:** Linear correlation misses non-linear predictive relationships.

## **Step 7: Feature-Feature Relationships**
**Why:** Detecting correlations and redundancy helps prevent multicollinearity and informs feature selection or dimensionality reduction.
1. Correlation matrix
   * Identify multicollinearity (`>0.8–0.9`)
   * **Why:** Highly correlated features can destabilize some models (linear models, logistic regression).
2. Interaction check
   * Scatter plots, crosstabs, pivoted stats
   * **Why:** Reveals potential feature interactions worth engineering.

## **Step 8: Outlier and Anomaly Detection**
**Why:** Outliers can degrade model generalization and distort feature-target relationships.
1. Numeric: Z-score / IQR, boxplots
2. Categorical: rare/mislabelled categories
3. Multivariate: PCA, t-SNE, Isolation Forest
4. **Why:** Ensures models learn representative patterns rather than noise.

## **Step 9: Time/Sequence Considerations (if applicable)**
**Why:** Temporal or sequential dependencies can violate model assumptions if ignored.
1. Check datetime features: trends, seasonality
2. Lagged correlations
3. Leakage checks
4. **Why:** Prevents data leakage and allows creation of time-based features.

## **Step 10: Feature Engineering Opportunities (EDA-Inspired)**
**Why:** Thoughtful transformations and interactions revealed by EDA can improve model performance and interpretability.
1. Rare category grouping
2. Numeric binning
3. Feature interactions
4. Ordinal encoding
5. Skewed feature transformation

## **Step 11: Documentation**
**Why:** A record of your EDA ensures reproducibility, smooth preprocessing, and helps explain modeling decisions.
* Data dictionary: types, missing %, distributions, outliers
* Correlations, multicollinearity
* Target distribution & imbalance
* Planned preprocessing steps

### **Visualizations Checklist (Why each matters)**
* Histograms & KDE → understand distributions, skew, multimodality
* Boxplots & violin plots → detect outliers and feature spread
* Countplots / bar charts → categorical distribution & imbalance
* Heatmaps → feature correlations
* Pairplots → relationships between numeric features
* Missingness heatmap → detect patterns of missing data
* Target distribution plot → detect skew, balance