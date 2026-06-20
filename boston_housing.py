"""
Boston Housing Price Study
----------------------------
Predicts median house value in Boston suburbs using regression models.

Note: The original sklearn.datasets.load_boston() was removed from scikit-learn
due to ethical concerns about one of its features. We load the same dataset
directly from its original public CSV source instead.

Dataset columns:
CRIM     - per capita crime rate by town
ZN       - proportion of residential land zoned for large lots
INDUS    - proportion of non-retail business acres per town
CHAS     - Charles River dummy variable (1 if tract bounds river, else 0)
NOX      - nitric oxide concentration
RM       - average number of rooms per dwelling
AGE      - proportion of owner-occupied units built before 1940
DIS      - weighted distance to employment centers
RAD      - index of accessibility to radial highways
TAX      - property tax rate
PTRATIO  - pupil-teacher ratio by town
B        - proportion related to Black population by town (legacy feature, kept for historical dataset accuracy)
LSTAT    - % lower status of the population
MEDV     - Median value of owner-occupied homes in $1000s (TARGET)

How to use:
Run: python boston_housing.py
(Dataset is fetched automatically from a public CSV mirror — no manual download needed)
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
import joblib

# ----------------------------
# 1. Load data
# ----------------------------
COLUMN_NAMES = [
    "CRIM", "ZN", "INDUS", "CHAS", "NOX", "RM", "AGE", "DIS",
    "RAD", "TAX", "PTRATIO", "B", "LSTAT", "MEDV"
]

DATA_URL = "http://lib.stat.cmu.edu/datasets/boston"

def load_boston_data():
    """Loads the classic Boston housing dataset from its original CMU source."""
    raw_df = pd.read_csv(DATA_URL, sep=r"\s+", skiprows=22, header=None)
    data = np.hstack([raw_df.values[::2, :], raw_df.values[1::2, :2]])
    target = raw_df.values[1::2, 2]
    df = pd.DataFrame(data, columns=COLUMN_NAMES[:-1])
    df["MEDV"] = target
    return df

print("Loading Boston housing data...")
try:
    df = load_boston_data()
except Exception as e:
    print(f"Could not fetch from original source ({e}).")
    print("Download 'housing.csv' manually from: "
          "https://www.kaggle.com/datasets/vikrishnan/boston-house-prices "
          "and place it in this folder, then update load_boston_data() to read it locally.")
    raise

print(f"Loaded {df.shape[0]} rows, {df.shape[1]} columns")
print(df.head())

# ----------------------------
# 2. Exploratory Data Analysis
# ----------------------------
print("\nSummary statistics:")
print(df.describe())

print("\nMissing values per column:")
print(df.isnull().sum())

# Correlation heatmap
plt.figure(figsize=(12, 9))
sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="coolwarm")
plt.title("Feature Correlation Heatmap")
plt.tight_layout()
plt.savefig("correlation_heatmap.png")
plt.close()
print("Saved correlation_heatmap.png")

# Distribution of target variable
plt.figure(figsize=(8, 5))
sns.histplot(df["MEDV"], kde=True)
plt.title("Distribution of Median House Value (MEDV)")
plt.xlabel("MEDV ($1000s)")
plt.tight_layout()
plt.savefig("medv_distribution.png")
plt.close()
print("Saved medv_distribution.png")

# Scatter plot of most correlated feature (RM = rooms) vs price
plt.figure(figsize=(8, 5))
sns.scatterplot(x=df["RM"], y=df["MEDV"])
plt.title("Rooms per Dwelling vs House Price")
plt.xlabel("Average Rooms (RM)")
plt.ylabel("MEDV ($1000s)")
plt.tight_layout()
plt.savefig("rooms_vs_price.png")
plt.close()
print("Saved rooms_vs_price.png")

# ----------------------------
# 3. Prepare data
# ----------------------------
X = df.drop("MEDV", axis=1)
y = df["MEDV"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# ----------------------------
# 4. Train models
# ----------------------------
def evaluate(name, y_true, y_pred):
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    mae = mean_absolute_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred)
    print(f"\n{name} Results:")
    print(f"  RMSE: {rmse:.3f}")
    print(f"  MAE:  {mae:.3f}")
    print(f"  R2:   {r2:.3f}")
    return {"model": name, "rmse": rmse, "mae": mae, "r2": r2}

results = []

print("\nTraining Linear Regression...")
lr = LinearRegression()
lr.fit(X_train_scaled, y_train)
lr_preds = lr.predict(X_test_scaled)
results.append(evaluate("Linear Regression", y_test, lr_preds))

print("\nTraining Random Forest Regressor...")
rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)  # tree models don't need scaling
rf_preds = rf.predict(X_test)
results.append(evaluate("Random Forest", y_test, rf_preds))

# ----------------------------
# 5. Compare models
# ----------------------------
results_df = pd.DataFrame(results)
print("\nModel comparison:")
print(results_df)

best_row = results_df.loc[results_df["r2"].idxmax()]
print(f"\nBest model: {best_row['model']} (R2 = {best_row['r2']:.3f})")

# Plot predicted vs actual for the best model
best_preds = rf_preds if best_row["model"] == "Random Forest" else lr_preds
plt.figure(figsize=(8, 6))
plt.scatter(y_test, best_preds, alpha=0.6)
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--")
plt.xlabel("Actual MEDV")
plt.ylabel("Predicted MEDV")
plt.title(f"Actual vs Predicted - {best_row['model']}")
plt.tight_layout()
plt.savefig("actual_vs_predicted.png")
plt.close()
print("Saved actual_vs_predicted.png")

# ----------------------------
# 6. Feature importance (Random Forest)
# ----------------------------
importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
plt.figure(figsize=(8, 6))
importances.plot(kind="bar")
plt.title("Feature Importance (Random Forest)")
plt.tight_layout()
plt.savefig("feature_importance.png")
plt.close()
print("Saved feature_importance.png")
print("\nTop 5 most important features:")
print(importances.head())

# ----------------------------
# 7. Save model
# ----------------------------
joblib.dump(rf, "boston_housing_model.pkl")
joblib.dump(scaler, "scaler.pkl")
print("\nSaved boston_housing_model.pkl and scaler.pkl")
