import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

INPUT_PATH = "../data/processed/dataset_gps_only.csv"
OUTPUT_PATH = "../models/"
RESULTS_PATH = "../results/"
FIGURES_PATH = "../results/figures/"

os.makedirs(OUTPUT_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

def load_data(filepath):
    df = pd.read_csv(filepath)
    print(f" Loaded: {df.shape[0]} rows × {df.shape[1]} columns")
    return df

def identify_features_target(df):
    target_col = None
    for col in df.columns:
        if 'datatype' in col.lower() or 'label' in col.lower() or 'type' in col.lower() or 'class' in col.lower():
            target_col = col
            break
    
    if target_col is None:
        target_col = df.columns[-1]
    
    print(f" Target column: {target_col}")
    
    feature_cols = [col for col in df.columns if col != target_col]
    X = df[feature_cols].copy()
    y = df[target_col].copy()
    
    string_cols = X.select_dtypes(include=['object']).columns
    if len(string_cols) > 0:
        print(f" Encoding {len(string_cols)} non-numeric columns...")
        le = LabelEncoder()
        for col in string_cols:
            X[col] = le.fit_transform(X[col].astype(str))
    
    if y.dtype == 'object':
        le_y = LabelEncoder()
        y = le_y.fit_transform(y)
        joblib.dump(le_y, f"{OUTPUT_PATH}label_encoder.pkl")
    
    return X, y, feature_cols, target_col

def correlation_analysis(X, feature_cols):
    numeric_X = X.select_dtypes(include=[np.number])
    
    if numeric_X.shape[1] == 0:
        print(" No numeric columns for correlation analysis")
        return None
    
    plt.figure(figsize=(14, 10))
    corr_matrix = numeric_X.corr()
    mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
    sns.heatmap(corr_matrix, mask=mask, cmap='coolwarm', center=0,
                square=True, linewidths=0.5, cbar_kws={"shrink": 0.8})
    plt.title('Feature Correlation Matrix', fontsize=16, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}correlation_matrix.png", dpi=300)
    plt.close()
    
    high_corr = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i):
            if abs(corr_matrix.iloc[i, j]) > 0.95:
                high_corr.append((corr_matrix.columns[i], corr_matrix.columns[j], corr_matrix.iloc[i, j]))
    
    if high_corr:
        print(f"\n Found {len(high_corr)} highly correlated pairs (>0.95)")
    
    return corr_matrix

def train_random_forest(X_train, y_train):
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    
    rf_model.fit(X_train, y_train)
    return rf_model

def evaluate_model(model, X_test, y_test):
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n Model Performance:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    
    return {
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred
    }

def plot_confusion_matrix(y_test, y_pred, target_col):
    cm = confusion_matrix(y_test, y_pred)
    
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.ylabel('Actual')
    plt.xlabel('Predicted')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}confusion_matrix.png", dpi=300)
    plt.close()

def plot_feature_importance(model, feature_cols, top_n=20):
    importances = model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    
    plt.figure(figsize=(10, 8))
    plt.barh(range(len(indices)), importances[indices][::-1], align='center')
    plt.yticks(range(len(indices)), [feature_cols[i][:30] for i in indices[::-1]])
    plt.xlabel('Feature Importance')
    plt.title(f'Top {top_n} Feature Importances', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}feature_importance.png", dpi=300)
    plt.close()
    
    print(f"\n Top 10 Features:")
    for i in range(min(10, len(indices))):
        print(f"   {i+1}. {feature_cols[indices[i]]}: {importances[indices[i]]:.4f}")
    
    return indices, importances

def save_results(model, metrics, feature_cols, indices, importances, target_col, X_train, X_test):
    joblib.dump(model, f"{OUTPUT_PATH}random_forest_model.pkl")
    print(f"\n Model saved to: {OUTPUT_PATH}random_forest_model.pkl")
    
    results_df = pd.DataFrame([metrics])
    results_df.to_csv(f"{RESULTS_PATH}model_metrics.csv", index=False)
    
    importance_df = pd.DataFrame({
        'feature': [feature_cols[i] for i in indices],
        'importance': importances[indices]
    })
    importance_df.to_csv(f"{RESULTS_PATH}feature_importance.csv", index=False)
    
    report = f"""
===========================================================
GPS SPOOFING DETECTION - MODEL TRAINING REPORT
===========================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Model: Random Forest Classifier

DATASET INFORMATION
-------------------
Total Samples: {len(X_train) + len(X_test)}
Training Samples: {len(X_train)} ({len(X_train)/(len(X_train)+len(X_test))*100:.1f}%)
Testing Samples: {len(X_test)} ({len(X_test)/(len(X_train)+len(X_test))*100:.1f}%)
Features: {len(feature_cols)}
Target Column: {target_col}

MODEL PERFORMANCE
-----------------
Accuracy:  {metrics['accuracy']:.4f}
Precision: {metrics['precision']:.4f}
Recall:    {metrics['recall']:.4f}
F1 Score:  {metrics['f1_score']:.4f}

TOP 10 FEATURES
---------------
"""
    
    for i in range(min(10, len(indices))):
        report += f"{i+1}. {feature_cols[indices[i]]}: {importances[indices[i]]:.4f}\n"
    
    report += "\n==========================================================="
    
    with open(f"{RESULTS_PATH}model_training_report.txt", 'w') as f:
        f.write(report)
    
    print(f" Results saved to: {RESULTS_PATH}")

def main():
    print("\n" + "="*80)
    print(" GPS SPOOFING DETECTION - FEATURE CORRELATION & RF TRAINING")
    print("="*80)
    print(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    df = load_data(INPUT_PATH)
    X, y, feature_cols, target_col = identify_features_target(df)
    
    print(f"\n Features: {len(feature_cols)}")
    print(f" Samples: {len(X)}")
    
    correlation_analysis(X, feature_cols)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n Training set: {len(X_train)} samples")
    print(f" Testing set: {len(X_test)} samples")
    
    model = train_random_forest(X_train, y_train)
    metrics = evaluate_model(model, X_test, y_test)
    plot_confusion_matrix(y_test, metrics['predictions'], target_col)
    indices, importances = plot_feature_importance(model, feature_cols)
    save_results(model, metrics, feature_cols, indices, importances, target_col, X_train, X_test)
    
    print("\n" + "="*80)
    print(" COMPLETED SUCCESSFULLY")
    print("="*80)

if __name__ == "__main__":
    main()