# Boston Housing Price Study

Predicts median house prices in Boston suburbs using regression models, and studies which features drive housing prices.

## Problem
Given housing/neighborhood features (crime rate, rooms, distance to employment centers, etc.), predict the median house value (MEDV).

## Dataset
The classic Boston Housing dataset (506 rows, 13 features). Originally available via `sklearn.datasets.load_boston()`, but removed from scikit-learn 1.2+ due to an ethical concern with one encoded feature (this is explained in the script and worth mentioning in your report — it shows awareness of responsible ML practice).

The script loads it directly from the original CMU source, exactly as recommended in scikit-learn's own documentation.

**If the CMU server is down**, download `housing.csv` from [this Kaggle mirror](https://www.kaggle.com/datasets/vikrishnan/boston-house-prices) instead and load it with `pd.read_csv()`.

## Approach
1. Load data and run EDA (correlation heatmap, distributions, scatter plots).
2. Split into train/test sets.
3. Train two models: **Linear Regression** (scaled features) and **Random Forest Regressor**.
4. Evaluate using RMSE, MAE, and R².
5. Compare models and visualize actual vs predicted prices.
6. Identify which features matter most (feature importance from Random Forest).

## How to run
```bash
pip install -r requirements.txt
python boston_housing.py
```

## Results
The script prints RMSE, MAE, and R² for both models and picks the best one automatically. Random Forest typically outperforms Linear Regression on this dataset (R² ~0.85-0.90 vs ~0.65-0.75) because housing price relationships aren't purely linear.

Outputs: `correlation_heatmap.png`, `medv_distribution.png`, `rooms_vs_price.png`, `actual_vs_predicted.png`, `feature_importance.png`, `boston_housing_model.pkl`

## Key insight for your report
`RM` (average rooms per dwelling) and `LSTAT` (% lower status population) are typically the strongest predictors of price — more rooms = higher price, higher LSTAT = lower price.

## Possible improvements (future work)
- Try Gradient Boosting (XGBoost/LightGBM) for potentially better accuracy
- Hyperparameter tuning with GridSearchCV/RandomizedSearchCV
- Check for and handle outliers more rigorously
- Cross-validation instead of a single train/test split for more robust evaluation
