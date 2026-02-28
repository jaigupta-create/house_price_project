import pandas as pd
import numpy as np

# Load the house price dataset
df = pd.read_csv(r'try2/train.csv')

# Drop columns with > 40% missing values (reduces columns from 81)
missing_pct = df.isnull().mean()
cols_to_drop = missing_pct[missing_pct > 0.4].index.tolist()
df = df.drop(columns=cols_to_drop + ['Id'])

# print(f"Dataset Loaded! Dropped {len(cols_to_drop)} high-null columns.")
# print(f"Remaining columns to process: {df.shape[1]}")

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline

# Separate target (SalePrice) from predictors
X = df.drop('SalePrice', axis=1)
y = df['SalePrice']

# Identify column types
num_cols = X.select_dtypes(include=['int64', 'float64']).columns
cat_cols = X.select_dtypes(include=['object']).columns

# Create transformers
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

cat_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='None')),
    ('onehot', OneHotEncoder(handle_unknown='ignore'))
])

preprocessor = ColumnTransformer(
    transformers=[
        ('num', num_transformer, num_cols),
        ('cat', cat_transformer, cat_cols)
    ])

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor

# Model 1: Linear Regression
model_lr = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', LinearRegression())
])

# Model 2: Random Forest
model_rf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('regressor', RandomForestRegressor(n_estimators=100, random_state=42))
])

# Split: 80% Train, 20% Test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train both
model_lr.fit(X_train, y_train)
model_rf.fit(X_train, y_train)

print("Training Complete for Linear Regression and Random Forest.")

from sklearn.metrics import r2_score, mean_absolute_error

# Predict
y_pred_lr = model_lr.predict(X_test)
y_pred_rf = model_rf.predict(X_test)

# Calculate Metrics
r2_lr = r2_score(y_test, y_pred_lr)
mae_lr = mean_absolute_error(y_test, y_pred_lr)

r2_rf = r2_score(y_test, y_pred_rf)
mae_rf = mean_absolute_error(y_test, y_pred_rf)

print(f"Linear Regression R2: {r2_lr:.4f} | Error: ${mae_lr:,.2f}")
print(f"Random Forest R2: {r2_rf:.4f} | Error: ${mae_rf:,.2f}")

# Optional: Comparison Logic
if r2_rf > r2_lr:
    print("\nConclusion: Random Forest performed better than Linear Regression.")

import joblib

# Save the entire pipeline (including preprocessor and model)
joblib.dump(model_rf, 'house_model.pkl')
print("Model saved as house_model.pkl")