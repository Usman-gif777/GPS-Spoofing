import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix
from sklearn.preprocessing import LabelEncoder
from datetime import datetime
import joblib
import warnings
warnings.filterwarnings('ignore')

try:
    from xgboost import XGBClassifier
    XGB_AVAILABLE = True
except ImportError:
    XGB_AVAILABLE = False
    print(" XGBoost not installed. Install with: pip install xgboost")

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

def prepare_data(df):
    target_col = None
    for col in df.columns:
        if 'datatype' in col.lower() or 'label' in col.lower() or 'type' in col.lower():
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

def train_random_forest(X_train, y_train):
    print("\n Training Random Forest...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        max_depth=10,
        random_state=42,
        n_jobs=-1
    )
    rf_model.fit(X_train, y_train)
    return rf_model

def train_xgboost(X_train, y_train):
    if not XGB_AVAILABLE:
        return None
    
    print("\n Training XGBoost...")
    xgb_model = XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        random_state=42,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    xgb_model.fit(X_train, y_train)
    return xgb_model

def evaluate_model(model, X_test, y_test, model_name):
    y_pred = model.predict(X_test)
    
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test, y_pred, average='weighted', zero_division=0)
    
    print(f"\n {model_name} Performance:")
    print(f"   Accuracy:  {accuracy:.4f}")
    print(f"   Precision: {precision:.4f}")
    print(f"   Recall:    {recall:.4f}")
    print(f"   F1 Score:  {f1:.4f}")
    
    return {
        'model': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'predictions': y_pred
    }

def cross_validate_model(model, X, y, model_name, cv=5):
    scores = cross_val_score(model, X, y, cv=cv, scoring='f1_weighted')
    print(f"\n {model_name} Cross-Validation F1 Scores: {scores}")
    print(f"   Mean F1: {scores.mean():.4f} (+/- {scores.std() * 2:.4f})")
    return scores

def plot_model_comparison(results):
    models = [r['model'] for r in results]
    f1_scores = [r['f1_score'] for r in results]
    
    plt.figure(figsize=(10, 6))
    bars = plt.bar(models, f1_scores, color=['green', 'blue', 'orange'][:len(models)])
    plt.ylim(0.99, 1.0)
    plt.ylabel('F1 Score')
    plt.title('Model Comparison - F1 Scores', fontsize=14, fontweight='bold')
    
    for bar, score in zip(bars, f1_scores):
        plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() - 0.0005,
                f'{score:.4f}', ha='center', va='top', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}model_comparison.png", dpi=300)
    plt.show()

def plot_confusion_matrices(y_test, predictions_dict):
    fig, axes = plt.subplots(1, len(predictions_dict), figsize=(12, 4))
    
    if len(predictions_dict) == 1:
        axes = [axes]
    
    for ax, (model_name, y_pred) in zip(axes, predictions_dict.items()):
        cm = confusion_matrix(y_test, y_pred)
        sns_heatmap = None
        try:
            import seaborn as sns
            sns_heatmap = sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax)
        except:
            ax.imshow(cm, interpolation='nearest', cmap='Blues')
            ax.set_xticks([0, 1])
            ax.set_yticks([0, 1])
            for i in range(cm.shape[0]):
                for j in range(cm.shape[1]):
                    ax.text(j, i, str(cm[i, j]), ha='center', va='center')
        
        ax.set_title(f'{model_name}', fontweight='bold')
        ax.set_ylabel('Actual')
        ax.set_xlabel('Predicted')
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}comparison_confusion_matrices.png", dpi=300)
    plt.show()

def save_comparison_results(results, cv_scores_dict, feature_cols=None):
    results_df = pd.DataFrame(results)
    results_df.to_csv(f"{RESULTS_PATH}model_comparison.csv", index=False)
    
    report = f"""
===========================================================
GPS SPOOFING DETECTION - MODEL COMPARISON REPORT
===========================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

MODEL PERFORMANCE COMPARISON
---------------------------
"""
    
    for r in results:
        report += f"""
{r['model']}:
   Accuracy:  {r['accuracy']:.4f}
   Precision: {r['precision']:.4f}
   Recall:    {r['recall']:.4f}
   F1 Score:  {r['f1_score']:.4f}
"""
    
    if cv_scores_dict:
        report += "\nCROSS-VALIDATION RESULTS (5-Fold F1 Scores)\n"
        report += "-" * 40 + "\n"
        for model_name, scores in cv_scores_dict.items():
            report += f"{model_name}:\n   Scores: {scores}\n   Mean F1: {scores.mean():.4f} (+/- {scores.std()*2:.4f})\n"
    
    if results:
        best_model = max(results, key=lambda x: x['f1_score'])
        report += f"\nBEST MODEL: {best_model['model']} with F1 Score = {best_model['f1_score']:.4f}\n"
    
    report += "\n==========================================================="
    
    with open(f"{RESULTS_PATH}model_comparison_report.txt", 'w') as f:
        f.write(report)
    
    print(f"\n Results saved to: {RESULTS_PATH}")

def save_best_model(models, results):
    best_model_name = max(results, key=lambda x: x['f1_score'])['model']
    best_model = models[best_model_name]
    
    joblib.dump(best_model, f"{OUTPUT_PATH}best_model.pkl")
    print(f"\n Best model ({best_model_name}) saved to: {OUTPUT_PATH}best_model.pkl")

def main():
    print("\n" + "="*80)
    print(" GPS SPOOFING DETECTION - XGBOOST & MODEL COMPARISON")
    print("="*80)
    print(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")
    
    df = load_data(INPUT_PATH)
    X, y, feature_cols, target_col = prepare_data(df)
    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"\n Training set: {len(X_train)} samples")
    print(f" Testing set: {len(X_test)} samples")
    
    models = {}
    results = []
    predictions_dict = {}
    cv_scores_dict = {}
    
    rf_model = train_random_forest(X_train, y_train)
    models['Random Forest'] = rf_model
    rf_results = evaluate_model(rf_model, X_test, y_test, 'Random Forest')
    results.append(rf_results)
    predictions_dict['Random Forest'] = rf_results['predictions']
    
    rf_cv_scores = cross_validate_model(rf_model, X, y, 'Random Forest')
    cv_scores_dict['Random Forest'] = rf_cv_scores
    
    if XGB_AVAILABLE:
        xgb_model = train_xgboost(X_train, y_train)
        if xgb_model:
            models['XGBoost'] = xgb_model
            xgb_results = evaluate_model(xgb_model, X_test, y_test, 'XGBoost')
            results.append(xgb_results)
            predictions_dict['XGBoost'] = xgb_results['predictions']
            
            xgb_cv_scores = cross_validate_model(xgb_model, X, y, 'XGBoost')
            cv_scores_dict['XGBoost'] = xgb_cv_scores
    
    plot_model_comparison(results)
    plot_confusion_matrices(y_test, predictions_dict)
    save_comparison_results(results, cv_scores_dict, feature_cols)
    save_best_model(models, results)
    
    print("\n" + "="*80)
    print(" COMPLETED SUCCESSFULLY")
    print("="*80)

if __name__ == "__main__":
    main()