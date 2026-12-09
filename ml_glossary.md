# Machine Learning Glossary

---

# Logistic Regression

## What It Is
A linear classification algorithm that predicts the probability of a sample belonging to a class using a logistic (sigmoid) function.

## How It Works

1. Compute a weighted sum of features:

   z = w₁x₁ + w₂x₂ + ... + b

2. Apply the sigmoid function:

   P(y=1) = 1 / (1 + e⁻ᶻ)

3. Predict the class based on a probability threshold (commonly 0.5).

## Strengths

- Fast to train
- Highly interpretable
- Works well on small datasets
- Excellent baseline model

## Weaknesses

- Assumes a linear decision boundary
- Cannot naturally model complex nonlinear relationships
- Requires feature engineering

---

# XGBoost

## What It Is

A Gradient Boosting Decision Tree (GBDT) algorithm that builds trees sequentially, with each new tree correcting errors made by previous trees.

## How It Works

1. Build an initial decision tree.
2. Calculate prediction errors.
3. Train another tree to reduce those errors.
4. Repeat until performance converges.

## Strengths

- Strong performance on tabular data
- Captures nonlinear relationships
- Handles feature interactions automatically
- Often wins ML competitions

## Weaknesses

- More hyperparameters to tune
- Slower training than LightGBM
- Less interpretable than Logistic Regression

---

# LightGBM

## What It Is

A Gradient Boosting Decision Tree framework optimized for speed and scalability.

## How It Works

Unlike XGBoost's level-wise growth, LightGBM grows trees leaf-wise.

Level-wise (XGBoost):

Root
├─ Left
└─ Right

Leaf-wise (LightGBM):

Root
 └─ Most promising leaf
      └─ Expanded further

This allows LightGBM to reduce errors more aggressively.

## Strengths

- Very fast training
- Low memory usage
- Excellent for large datasets
- Often matches or outperforms XGBoost

## Weaknesses

- Can overfit on smaller datasets
- Less explainable than Logistic Regression

---

# Logistic Regression vs XGBoost vs LightGBM

| Aspect | Logistic Regression | XGBoost | LightGBM |
|----------|----------|----------|----------|
| Model Type | Linear | Gradient Boosted Trees | Gradient Boosted Trees |
| Interpretability | High | Medium | Medium |
| Training Speed | Very Fast | Moderate | Fast |
| Handles Nonlinearity | No | Yes | Yes |
| Feature Engineering | High | Low | Low |
| Scaling Required | Usually Yes | No | No |
| Typical Performance | Baseline | Strong | Strongest / Fastest |

## Rule of Thumb

- Logistic Regression → baseline model
- XGBoost → strong benchmark
- LightGBM → speed and performance benchmark

---

# Optuna

## What It Is

A hyperparameter optimization framework that automatically searches for the best machine learning model parameters.

## Why It Is Useful

Instead of manually testing parameter combinations, Optuna intelligently explores the search space and finds high-performing configurations.

## Common LightGBM Parameters Tuned

- num_leaves
- learning_rate
- min_child_samples
- feature_fraction
- bagging_fraction
- lambda_l1
- lambda_l2

## Key Concept

Trial = One model training run with a particular parameter configuration.

## Benefits

- Often achieves better performance than default parameters
- More efficient than Grid Search
- Supports pruning of poor-performing trials
- Widely used in machine learning competitions and research

## Simple Analogy

LightGBM is the race car.

Optuna is the engineer continuously adjusting the car's settings until it achieves its fastest lap time.

---

# ROC-AUC

## What It Is

ROC-AUC measures how well a model separates positive and negative classes across all classification thresholds.

ROC = Receiver Operating Characteristic

AUC = Area Under the Curve

## Intuition

ROC-AUC represents:

"The probability that a randomly chosen positive example receives a higher score than a randomly chosen negative example."

## Interpretation

- 1.00 = Perfect
- 0.90+ = Excellent
- 0.80+ = Good
- 0.70+ = Fair
- 0.50 = Random guessing

## Why It Matters

Unlike Accuracy, ROC-AUC remains useful when classes are imbalanced.

---

# F1 Score

## What It Is

A metric that balances Precision and Recall.

## Formula

F1 = 2 × (Precision × Recall) / (Precision + Recall)

## Components

Precision:

TP / (TP + FP)

Recall:

TP / (TP + FN)

## Intuition

F1 gives a high score only when both Precision and Recall are high.

## When to Use

Useful when:

- Dataset is imbalanced
- False positives matter
- False negatives matter

Examples:

- Fraud Detection
- Disease Diagnosis
- Spam Detection

---

# Wilcoxon Signed-Rank Test

## What It Is

A non-parametric statistical test used to compare two paired sets of results.

## Purpose

Determine whether the performance difference between two methods is statistically significant.

## Common Use in Machine Learning

Comparing model performance across multiple datasets.

Example:

- TabPFN vs LightGBM
- LightGBM vs XGBoost
- XGBoost vs Logistic Regression

## Why Use It?

Unlike a paired t-test, it does not assume the performance differences are normally distributed.

## Input

Two paired score lists:

LightGBM:
[0.85, 0.91, 0.78, 0.89]

TabPFN:
[0.88, 0.90, 0.83, 0.91]

## Output

A p-value.

### Interpretation

p < 0.05

Performance difference is statistically significant.

p ≥ 0.05

Insufficient evidence that the methods differ.

## Simple Analogy

Imagine two football teams play 20 matches against each other.

The Wilcoxon Signed-Rank Test asks:

"Did one team consistently perform better, or could the results have occurred by chance?"

---

# Imputation

## What It Is

The process of replacing missing values in a dataset.

Example:

| Age |
|------|
| 25 |
| ? |
| 40 |

After imputation:

| Age |
|------|
| 25 |
| 32.5 |
| 40 |

## Common Types

### Mean Imputation

Replace with the average value.

### Median Imputation

Replace with the middle value.

Best when outliers exist.

### Most Frequent Imputation

Replace with the most common category.

Used for categorical features.

### Constant Imputation

Replace with a fixed value such as 0.

## Why It Is Needed

Many algorithms cannot handle missing values directly.

Examples:

- Logistic Regression
- SVM
- Neural Networks

---

# One-Hot Encoding (OHE)

## What It Is

A technique used to convert categorical variables into numerical features.

## Example

Original:

| Color |
|---------|
| Red |
| Blue |
| Green |

After One-Hot Encoding:

| Red | Blue | Green |
|------|------|------|
| 1 | 0 | 0 |
| 0 | 1 | 0 |
| 0 | 0 | 1 |

## Why It Is Needed

Machine learning models work with numbers, not text.

OHE avoids creating a false ordering between categories.

## Good For

- Logistic Regression
- Neural Networks
- Most classical ML models

---

# StandardScaler

## What It Is

A preprocessing technique that standardizes numerical features.

## Formula

x' = (x - μ) / σ

Where:

- μ = mean
- σ = standard deviation

## Effect

Transforms data to:

- Mean ≈ 0
- Standard Deviation ≈ 1

## Example

Original:

| Income |
|---------|
| 30000 |
| 60000 |
| 90000 |

After Scaling:

| Income_scaled |
|---------|
| -1.22 |
| 0.00 |
| 1.22 |

## Why It Is Useful

Improves optimization for:

- Logistic Regression
- SVM
- Neural Networks
- K-Nearest Neighbors

## Not Usually Needed For

Tree-based models:

- Decision Trees
- Random Forests
- XGBoost
- LightGBM

Reason: Trees are scale invariant because they care about ordering, not magnitude.

---

# ColumnTransformer

## What It Is

A Scikit-Learn utility that applies different preprocessing steps to different columns in a dataset.

It allows numerical and categorical features to be processed separately within a single pipeline.

---

## Why It Is Needed

Real-world datasets often contain mixed feature types:

| Age | Salary | Gender | Country |
|------|----------|----------|----------|
| 25 | 50000 | Male | Malaysia |
| 30 | ? | Female | Singapore |

Different columns require different preprocessing:

- Numerical features → Imputation + Scaling
- Categorical features → Imputation + One-Hot Encoding

ColumnTransformer automates this process.

---

## How It Works

Example workflow:

Numerical Columns
├─ Median Imputer
└─ StandardScaler

Categorical Columns
├─ Most Frequent Imputer
└─ One-Hot Encoder

↓ Combine Results

Final Processed Dataset

---

## Example

```python
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

num_features = ["age", "salary"]
cat_features = ["gender", "country"]

numeric_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler())
])

categorical_pipeline = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder())
])

preprocessor = ColumnTransformer([
    ("num", numeric_pipeline, num_features),
    ("cat", categorical_pipeline, cat_features)
])
```

---

## Output Example

Input:

| Age | Gender |
|------|------|
| 25 | Male |
| 30 | Female |

After preprocessing:

| Age_Scaled | Male | Female |
|------------|------|------|
| -1.00 | 1 | 0 |
| 1.00 | 0 | 1 |

---

## Benefits

- Keeps preprocessing organized
- Prevents data leakage
- Works seamlessly with Pipelines
- Standard approach for tabular machine learning projects
- Makes experiments reproducible

---

## Common Usage

Logistic Regression Pipeline:

```python
Pipeline([
    ("preprocessor", preprocessor),
    ("model", LogisticRegression())
])
```

XGBoost Pipeline:

```python
Pipeline([
    ("preprocessor", preprocessor),
    ("model", XGBClassifier())
])
```

LightGBM Pipeline:

```python
Pipeline([
    ("preprocessor", preprocessor),
    ("model", LGBMClassifier())
])
```

---

## Relationship to Other Concepts

ColumnTransformer is the component that combines:

- Imputation
- One-Hot Encoding (OHE)
- StandardScaler

into a single preprocessing workflow before the data reaches the machine learning model.

## Simple Analogy

Think of ColumnTransformer as an airport security system:

- Numerical data goes through one screening lane (Imputer + Scaler)
- Categorical data goes through another screening lane (Imputer + OHE)
- After screening, everyone boards the same flight (the machine learning model)

Without ColumnTransformer, you would have to manually process each feature group separately.

---

# TabPFN v2

## What It Is

TabPFN (Tabular Prior-data Fitted Network) v2 is a foundation model for tabular machine learning.

## Core Idea

Instead of training a traditional model from scratch on every dataset, TabPFN is pre-trained on millions of synthetic learning tasks and can perform classification or regression directly on new tabular datasets.

## Why It Is Interesting

- Requires little to no hyperparameter tuning
- Performs exceptionally well on small datasets
- Can outperform traditional methods on many benchmark tasks
- Provides predictions in seconds

## Simple Analogy

Traditional ML:

"Learn from your dataset."

TabPFN:

"Use experience gained from millions of previous datasets to make predictions on a new one."