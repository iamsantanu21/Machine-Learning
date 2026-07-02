# Machine Learning

Assignment notebooks for a **Machine Learning** course (M.Tech. Network & Information Security). The repository contains two Jupyter notebooks that work through supervised-learning tasks end to end — data loading, exploratory analysis, preprocessing, model training, and evaluation — using **scikit-learn**, **pandas**, **NumPy**, **matplotlib**, and **seaborn**.

## Contents

### `ML_assignment.ipynb` — Regression + Classification
Two datasets, two problem types:

1. **Student Alcohol Consumption dataset (UCI)** — a **Linear Regression** task predicting a continuous target (student performance / consumption), evaluated with R², MSE, and MAE.
2. **Stroke Prediction dataset (Kaggle)** — a **binary classification** task comparing five models:
   - Logistic Regression
   - K-Nearest Neighbors (KNN)
   - Support Vector Machine (SVM)
   - Decision Tree
   - Random Forest

   Models are assessed with accuracy, confusion matrices, and classification reports.

### `ML_Assignment2.ipynb` — Heart Disease (Cleveland) end-to-end pipeline
A complete classification pipeline on the **Cleveland Heart Disease** dataset:

- Data loading, basic info and missing-value handling, and target conversion to a binary label.
- **EDA** — distributions and feature relationships (seaborn/matplotlib).
- Train/test split with a preprocessing pipeline (`ColumnTransformer`, `StandardScaler`, `OneHotEncoder`).
- Five models: **Logistic Regression, KNN, SVM (RBF) with a small GridSearch, Decision Tree, and Random Forest**.
- Model comparison plus inspection of Logistic Regression coefficients for interpretability.

Both notebooks use scikit-learn `Pipeline`s to chain preprocessing with estimators and `GridSearchCV` for hyperparameter tuning.

## Requirements

- **Python 3** with Jupyter, and:
  ```bash
  pip install jupyter pandas numpy scikit-learn matplotlib seaborn
  ```

## Running

```bash
jupyter notebook          # or: jupyter lab
```
Open a notebook and run the cells top to bottom.

> **Datasets:** the notebooks read the Student Alcohol Consumption (UCI), Stroke Prediction (Kaggle), and Cleveland Heart Disease datasets. These data files are **not included** in the repository — download them from their sources and update the file paths in the loading cells before running.

## Notes

- These are academic assignments demonstrating the standard supervised-learning workflow (EDA → preprocessing → model training → evaluation → comparison).
- The notebooks contain saved outputs (plots, metrics), so they can be reviewed without re-running, but reproducing results requires the datasets above.
