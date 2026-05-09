import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
from datetime import datetime

DATASET_PATH = "../data/raw/Full_Dataset.csv"
PROCESSED_PATH = "../data/processed/"
RESULTS_PATH = "../results/"

os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)

def print_header():
    print("\n" + "="*80)
    print(" GPS SPOOFING DETECTION USING MACHINE LEARNING")
    print("="*80)
    print(f" Student: Usman Masih")
    print(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

def load_dataset(filepath):
    print("\n[1] Loading dataset...")
    
    if not os.path.exists(filepath):
        print(f" ERROR: File not found at {filepath}")
        return None
    
    df = pd.read_csv(filepath)
    print(f" Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    print(f" Memory: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB")
    return df

def explore_data(df):
    print("\n[2] Exploring dataset...")
    print("-" * 50)
    
    print("\n First 5 rows:")
    print(df.head())
    
    print("\n Last 5 rows:")
    print(df.tail())
    
    print("\n Column Information:")
    for i, col in enumerate(df.columns):
        dtype = df[col].dtype
        non_null = df[col].count()
        null_count = df[col].isnull().sum()
        print(f"   {i+1:2d}. {col:25s} | Type: {str(dtype):8s} | Non-null: {non_null:6d} | Null: {null_count:4d}")

def check_missing_values(df):
    print("\n[3] Checking for missing values...")
    print("-" * 50)
    
    missing = df.isnull().sum()
    missing_pct = (missing / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Column': missing.index,
        'Missing_Count': missing.values,
        'Missing_Percentage': missing_pct.values
    })
    
    missing_with_data = missing_df[missing_df['Missing_Count'] > 0]
    
    if len(missing_with_data) == 0:
        print(" No missing values found")
    else:
        print(" Missing values found:")
        print(missing_with_data.to_string(index=False))
    
    return missing

def check_duplicates(df):
    print("\n[4] Checking for duplicate rows...")
    print("-" * 50)
    
    duplicates = df.duplicated().sum()
    
    if duplicates == 0:
        print(" No duplicate rows found")
    else:
        print(f" Found {duplicates:,} duplicate rows ({duplicates/len(df)*100:.2f}%)")
    
    return duplicates

def analyze_class_distribution(df):
    print("\n[5] Analyzing class distribution...")
    print("-" * 50)
    
    # Check for the actual column name in your dataset
    if 'dataType' in df.columns:
        class_col = 'dataType'
    elif 'label' in df.columns:
        class_col = 'label'
    else:
        print(" ERROR: No classification column found")
        print(f" Available columns: {df.columns.tolist()}")
        return None
    
    print(f" Using column: '{class_col}' for classification")
    
    # Get counts
    counts = df[class_col].value_counts().sort_index()
    
    # Display what we found
    print(f"\n Unique values in '{class_col}': {counts.index.tolist()}")
    
    # For binary classification, identify which is normal vs spoofed
    # Assuming 0 = normal, 1 = spoofed (common convention)
    normal_val = 0
    spoofed_val = 1
    
    normal_count = counts.get(normal_val, 0)
    spoofed_count = counts.get(spoofed_val, 0)
    total = len(df)
    
    if normal_count == 0 and spoofed_count == 0:
        # Maybe it's using different values
        print(" Using first two values as classes")
        values = sorted(counts.index)
        if len(values) >= 2:
            normal_val = values[0]
            spoofed_val = values[1]
            normal_count = counts.get(normal_val, 0)
            spoofed_count = counts.get(spoofed_val, 0)
    
    normal_pct = (normal_count / total) * 100
    spoofed_pct = (spoofed_count / total) * 100
    
    # Display results
    print(f"\n Class Distribution:")
    print(f"   Class {normal_val}: {normal_count:8,} ({normal_pct:5.2f}%)")
    print(f"   Class {spoofed_val}: {spoofed_count:8,} ({spoofed_pct:5.2f}%)")
    print(f"   Total: {total:8,}")
    
    if abs(normal_pct - spoofed_pct) < 10:
        print("\n Dataset is well-balanced")
    else:
        print("\n Dataset is imbalanced")
    
    return {
        'normal_count': normal_count,
        'spoofed_count': spoofed_count,
        'normal_pct': normal_pct,
        'spoofed_pct': spoofed_pct,
        'total': total,
        'class_column': class_col
    }
def basic_statistics(df):
    print("\n[6] Generating statistical summary...")
    print("-" * 50)
    
    numerical_cols = df.select_dtypes(include=[np.number]).columns
    
    if len(numerical_cols) > 0:
        stats = df[numerical_cols].describe()
        print(stats)
        stats.to_csv(f"{RESULTS_PATH}statistical_summary.csv")
        print(f"\n Saved to: {RESULTS_PATH}statistical_summary.csv")
    else:
        print(" No numerical columns found")

def visualize_distribution(df, class_info):
    print("\n[7] Creating visualizations...")
    print("-" * 50)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    if class_info:
        labels = ['Normal', 'Spoofed']
        counts = [class_info['normal_count'], class_info['spoofed_count']]
        colors = ['green', 'red']
        
        axes[0].bar(labels, counts, color=colors, alpha=0.7)
        axes[0].set_title('Class Distribution', fontsize=14, fontweight='bold')
        axes[0].set_ylabel('Number of Samples')
        
        for i, v in enumerate(counts):
            axes[0].text(i, v + 100, f"{v:,}", ha='center', fontweight='bold')
    
    if class_info:
        sizes = [class_info['normal_pct'], class_info['spoofed_pct']]
        colors = ['green', 'red']
        explode = (0, 0.1)
        
        axes[1].pie(sizes, explode=explode, labels=labels, colors=colors,
                    autopct='%1.1f%%', shadow=True, startangle=90)
        axes[1].set_title('Class Distribution (%)', fontsize=14, fontweight='bold')
        axes[1].axis('equal')
    
    plt.tight_layout()
    plt.savefig(f"{RESULTS_PATH}figures/class_distribution.png", dpi=300, bbox_inches='tight')
    print(f" Saved to: {RESULTS_PATH}figures/class_distribution.png")
    plt.show()

def save_summary_report(df, missing, duplicates, class_info):
    print("\n[8] Saving summary report...")
    print("-" * 50)
    
    report = f"""
===========================================================
GPS SPOOFING DETECTION - DATA PREPARATION REPORT
===========================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Student: [YOUR NAME]

1. DATASET OVERVIEW
-------------------
Total Samples: {df.shape[0]:,}
Total Features: {df.shape[1]}
Memory Usage: {df.memory_usage(deep=True).sum() / 1024**2:.2f} MB

2. DATA QUALITY
---------------
Missing Values: {missing.sum()}
Duplicate Rows: {duplicates:,}

3. CLASS DISTRIBUTION
---------------------
Normal (0): {class_info['normal_count']:,} ({class_info['normal_pct']:.2f}%)
Spoofed (1): {class_info['spoofed_count']:,} ({class_info['spoofed_pct']:.2f}%)
Total: {class_info['total']:,}

===========================================================
"""
    
    report_path = f"{RESULTS_PATH}data_preparation_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f" Saved to: {report_path}")

def save_cleaned_data(df):
    print("\n[9] Saving dataset for next step...")
    print("-" * 50)
    
    output_path = f"{PROCESSED_PATH}dataset_original.csv"
    df.to_csv(output_path, index=False)
    
    print(f" Saved to: {output_path}")

def main():
    print_header()
    
    df = load_dataset(DATASET_PATH)
    if df is None:
        return
    
    explore_data(df)
    missing = check_missing_values(df)
    duplicates = check_duplicates(df)
    class_info = analyze_class_distribution(df)
    
    if class_info is None:
        return
    
    basic_statistics(df)
    
    try:
        visualize_distribution(df, class_info)
    except Exception as e:
        print(f" Visualization error: {e}")
    
    save_summary_report(df, missing, duplicates, class_info)
    save_cleaned_data(df)
    
    print("\n" + "="*80)
    print(" DAY 1 COMPLETED SUCCESSFULLY")
    print("="*80)

if __name__ == "__main__":
    main()