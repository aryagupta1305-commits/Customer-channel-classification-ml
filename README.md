# Customer Channel Classification (Logistic Regression, KNN & Decision Tree)

## Overview
Evaluates classification models on `customers.csv` (440 records, 8 columns, 0 missing values, 0 duplicates) to predict `Channel` using standardized features, train-test splits (80/20), ROC-AUC/F1 evaluation, and hyperparameter tuning.

## Tech Stack
- Python, Pandas, NumPy, Matplotlib, Seaborn, Statsmodels
- Scikit-learn (`StandardScaler`, `LabelEncoder`, `train_test_split`, `LogisticRegression`, `KNeighborsClassifier`, `DecisionTreeClassifier`, `RandomizedSearchCV`, metrics).

## Key Metrics & Results
- **Dataset:** 440 rows x 8 columns (3,520 total cells); target `Channel` has 2 classes (`Region` has 3 categories).
- **Logistic Regression:** Achieved 90.91% training accuracy and 93.18% testing accuracy (test size 0.2, `random_state=65`), with ROC-AUC 0.890.
- **KNN Classifier:** Achieved 92.05% training accuracy and 92.05% testing accuracy (`random_state=50`, 352 train / 88 test samples), with testing precision 1.00, recall 0.79, and F1-score 0.88.
- **Decision Tree:** Achieved 100.00% training accuracy vs. 86.36% testing accuracy, showing overfitting compared to Logistic Regression and KNN.

## How to Run
1. Place `customers.csv` in the project directory (or use the configured data source).
2. Install dependencies: `pip install pandas numpy matplotlib seaborn scikit-learn statsmodels jupyter`
3. Open the notebook in Jupyter Notebook and execute all cells.
