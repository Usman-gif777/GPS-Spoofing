"""
Fix Feature Mismatch - Retrain Model with 30 Features
Run this ONCE to fix the 31 vs 30 error
"""

import pandas as pd
import numpy as np
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier
from sklearn.metrics import f1_score
import os

print("="*60)
print("FIXING FEATURE MISMATCH - Retraining with 30 features")
print("="*60)

# Load data
data_path = "../data/processed/dataset_gps_only.csv"
df = pd.read_csv(data_path)
print(f"\n Loaded dataset: {df.shape[0]} rows × {df.shape[1]} columns")

# Find target column
target_col = None
for col in df.columns:
    if 'datatype' in col.lower() or 'label' in col.lower() or 'type' in col.lower():
        target_col = col
        break

if target_col is None:
    target_col = df.columns[-1]

print(f" Target column: {target_col}")

# Prepare features and target
feature_cols = [col for col in df.columns if col != target_col]
X = df[feature_cols].copy()
y = df[target_col].copy()

# Convert to numeric
X = X.apply(pd.to_numeric, errors='coerce')
X = X.fillna(0)

print(f" Features: {X.shape[1]}")
print(f" Samples: {X.shape[0]}")

# Split data
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\n Training set: {X_train.shape[0]} samples")
print(f" Testing set: {X_test.shape[0]} samples")

# Train Random Forest
print("\n Training Random Forest...")
rf = RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)
rf_f1 = f1_score(y_test, rf_pred, average='weighted')
print(f" Random Forest F1: {rf_f1:.4f}")

# Train XGBoost
print("\n Training XGBoost...")
xgb = XGBClassifier(n_estimators=100, max_depth=6, learning_rate=0.1, 
                    random_state=42, use_label_encoder=False, eval_metric='logloss')
xgb.fit(X_train, y_train)
xgb_pred = xgb.predict(X_test)
xgb_f1 = f1_score(y_test, xgb_pred, average='weighted')
print(f" XGBoost F1: {xgb_f1:.4f}")

# Save best model
if xgb_f1 >= rf_f1:
    best_model = xgb
    best_name = "XGBoost"
else:
    best_model = rf
    best_name = "Random Forest"

model_path = "../models/best_model.pkl"
joblib.dump(best_model, model_path)
print(f"\n✅ Saved best model ({best_name}) to: {model_path}")

# Save feature list for reference
feature_path = "../models/feature_list.txt"
with open(feature_path, 'w') as f:
    f.write('\n'.join(feature_cols))
print(f"✅ Saved feature list to: {feature_path}")

print("\n" + "="*60)
print(" FIX COMPLETE! Now 30 features will work correctly.")
print("="*60)