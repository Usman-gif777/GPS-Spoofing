import pandas as pd
import numpy as np
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

# CONFIGURATION

INPUT_PATH = "../data/processed/dataset_original.csv"
OUTPUT_PATH = "../data/processed/dataset_cleaned.csv"
PROCESSED_PATH = "../data/processed/"
RESULTS_PATH = "../results/"
FIGURES_PATH = "../results/figures/"

# Create directories if they don't exist
os.makedirs(PROCESSED_PATH, exist_ok=True)
os.makedirs(RESULTS_PATH, exist_ok=True)
os.makedirs(FIGURES_PATH, exist_ok=True)

# FUNCTION 1: print_header()
def print_header():
    """Display project header"""
    print("\n" + "="*80)
    print(" GPS SPOOFING DETECTION -  DATA CLEANING")
    print("="*80)
    print(f" Student: Usman Masih")
    print(f" Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("="*80 + "\n")

# =============================================================================
# FUNCTION 2: load_data()
# =============================================================================
def load_data(filepath):
    """Load the dataset """
    print("\n[1] Loading dataset ...")
    
    if not os.path.exists(filepath):
        print(f" ERROR: File not found at {filepath}")
        print(" Please run script first")
        return None
    
    df = pd.read_csv(filepath)
    print(f" Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    return df

# =============================================================================
# FUNCTION 3: remove_duplicates()
# =============================================================================
def remove_duplicates(df):
    """Remove duplicate rows from the dataset"""
    print("\n[2] Removing duplicate rows...")
    print("-" * 50)
    
    before = df.shape[0]
    duplicates = df.duplicated().sum()
    
    if duplicates > 0:
        df = df.drop_duplicates()
        after = df.shape[0]
        removed = before - after
        print(f" Found: {duplicates:,} duplicate rows")
        print(f" Removed: {removed:,} rows")
        print(f" Remaining: {after:,} rows")
    else:
        print(" No duplicates found")
    
    return df

# =============================================================================
# FUNCTION 4: analyze_missing_values()
# =============================================================================
def analyze_missing_values(df):
    """Analyze missing values in each column"""
    print("\n[3] Analyzing missing values...")
    print("-" * 50)
    
    missing_count = df.isnull().sum()
    missing_pct = (missing_count / len(df)) * 100
    
    missing_df = pd.DataFrame({
        'Column': missing_count.index,
        'Missing_Count': missing_count.values,
        'Missing_Percentage': missing_pct.values
    })
    
    missing_df = missing_df.sort_values('Missing_Percentage', ascending=False)
    
    # Save full report
    missing_df.to_csv(f"{RESULTS_PATH}missing_values_report.csv", index=False)
    
    # Print summary
    total_cols = len(df.columns)
    cols_with_missing = len(missing_df[missing_df['Missing_Count'] > 0])
    cols_100_pct = len(missing_df[missing_df['Missing_Percentage'] == 100])
    cols_50_pct = len(missing_df[missing_df['Missing_Percentage'] >= 50])
    
    print(f" Total columns: {total_cols}")
    print(f" Columns with missing values: {cols_with_missing}")
    print(f" Columns with 100% missing: {cols_100_pct}")
    print(f" Columns with ≥50% missing: {cols_50_pct}")
    print(f"\n Full report saved to: {RESULTS_PATH}missing_values_report.csv")
    
    return missing_df

# =============================================================================
# FUNCTION 5: remove_bad_columns()
# =============================================================================
def remove_bad_columns(df, missing_df, threshold=50):
    """Remove columns with too many missing values"""
    print("\n[4] Removing columns with high missing values...")
    print("-" * 50)
    print(f" Threshold: Removing columns with >{threshold}% missing values")
    
    before = df.shape[1]
    
    # Get columns to keep (missing percentage <= threshold)
    cols_to_keep = missing_df[missing_df['Missing_Percentage'] <= threshold]['Column'].tolist()
    
    # Also keep columns with 0 missing that might be useful
    zero_missing = missing_df[missing_df['Missing_Count'] == 0]['Column'].tolist()
    cols_to_keep = list(set(cols_to_keep + zero_missing))
    
    df = df[cols_to_keep]
    after = df.shape[1]
    removed = before - after
    
    print(f" Columns before: {before}")
    print(f" Columns after: {after}")
    print(f" Columns removed: {removed}")
    print(f"\n Kept columns: {', '.join(df.columns[:10])}...")
    
    return df

# =============================================================================
# FUNCTION 6: identify_gps_columns()
# =============================================================================
def identify_gps_columns(df):
    """Identify GPS-related columns for ML"""
    print("\n[5] Identifying GPS-related columns...")
    print("-" * 50)
    
    # Keywords that indicate GPS/navigation data
    gps_keywords = [
        'gps', 'lat', 'lon', 'heading', 'altitude', 'groundspeed',
        'roll', 'pitch', 'yaw', 'position', 'velocity', 'speed',
        'course', 'track', 'hdop', 'vdop', 'satellite', 'fix'
    ]
    
    gps_columns = []
    other_columns = []
    
    for col in df.columns:
        col_lower = col.lower()
        if any(keyword in col_lower for keyword in gps_keywords):
            gps_columns.append(col)
        else:
            other_columns.append(col)
    
    print(f" GPS-related columns: {len(gps_columns)}")
    print(f" Other columns: {len(other_columns)}")
    
    if gps_columns:
        print("\n GPS Columns found:")
        for i, col in enumerate(gps_columns[:10]):
            print(f"   {i+1}. {col}")
        if len(gps_columns) > 10:
            print(f"   ... and {len(gps_columns)-10} more")
    
    return gps_columns, other_columns

# =============================================================================
# FUNCTION 7: check_class_column()
# =============================================================================
def check_class_column(df):
    """Identify which column to use for classification"""
    print("\n[6] Identifying classification column...")
    print("-" * 50)
    
    possible_class_cols = []
    
    for col in df.columns:
        col_lower = col.lower()
        if any(x in col_lower for x in ['type', 'class', 'label', 'datatype']):
            possible_class_cols.append(col)
    
    if possible_class_cols:
        class_col = possible_class_cols[0]
        print(f" Using '{class_col}' as classification column")
        
        # Show distribution
        print(f"\n Distribution in '{class_col}':")
        counts = df[class_col].value_counts().sort_index()
        for val, count in counts.items():
            pct = (count / len(df)) * 100
            print(f"   {val}: {count:,} ({pct:.2f}%)")
        
        return class_col
    else:
        print(" WARNING: No classification column found!")
        return None

# =============================================================================
# FUNCTION 8: handle_missing_values_in_gps()
# =============================================================================
def handle_missing_values_in_gps(df, gps_columns):
    """Handle missing values in GPS columns"""
    print("\n[7] Handling missing values in GPS columns...")
    print("-" * 50)
    
    gps_df = df[gps_columns].copy()
    before_missing = gps_df.isnull().sum().sum()
    
    # For numerical columns, fill with mean
    numerical_cols = gps_df.select_dtypes(include=[np.number]).columns
    for col in numerical_cols:
        if gps_df[col].isnull().sum() > 0:
            mean_val = gps_df[col].mean()
            gps_df[col].fillna(mean_val, inplace=True)
    
    # For categorical columns, fill with mode
    categorical_cols = gps_df.select_dtypes(include=['object']).columns
    for col in categorical_cols:
        if gps_df[col].isnull().sum() > 0:
            mode_val = gps_df[col].mode()[0] if not gps_df[col].mode().empty else "Unknown"
            gps_df[col].fillna(mode_val, inplace=True)
    
    after_missing = gps_df.isnull().sum().sum()
    filled = before_missing - after_missing
    
    print(f" Missing values before: {before_missing}")
    print(f" Missing values after: {after_missing}")
    print(f" Values filled: {filled}")
    
    # Update the main dataframe
    for col in gps_columns:
        df[col] = gps_df[col]
    
    return df

# =============================================================================
# FUNCTION 9: visualize_cleaning_results()
# =============================================================================
def visualize_cleaning_results(before_shape, after_shape, before_missing, after_missing):
    """Visualize the results of cleaning"""
    print("\n[8] Creating visualization of cleaning results...")
    print("-" * 50)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Plot 1: Rows before/after
    axes[0].bar(['Before', 'After'], [before_shape[0], after_shape[0]], 
                color=['red', 'green'], alpha=0.7)
    axes[0].set_title('Rows After Duplicate Removal', fontsize=14)
    axes[0].set_ylabel('Number of Rows')
    
    for i, v in enumerate([before_shape[0], after_shape[0]]):
        axes[0].text(i, v + 1000, f"{v:,}", ha='center', fontweight='bold')
    
    # Plot 2: Columns before/after
    axes[1].bar(['Before', 'After'], [before_shape[1], after_shape[1]],
                color=['red', 'green'], alpha=0.7)
    axes[1].set_title('Columns After Feature Selection', fontsize=14)
    axes[1].set_ylabel('Number of Columns')
    
    for i, v in enumerate([before_shape[1], after_shape[1]]):
        axes[1].text(i, v + 1, f"{v}", ha='center', fontweight='bold')
    
    plt.tight_layout()
    plt.savefig(f"{FIGURES_PATH}cleaning_results.png", dpi=300)
    plt.show()
    print(f" Saved to: {FIGURES_PATH}cleaning_results.png")

# =============================================================================
# FUNCTION 10: save_cleaned_data()
# =============================================================================
def save_cleaned_data(df, class_col):
    """Save the cleaned dataset"""
    print("\n[9] Saving cleaned dataset...")
    print("-" * 50)
    
    # Save full cleaned dataset
    df.to_csv(OUTPUT_PATH, index=False)
    print(f" Full dataset saved to: {OUTPUT_PATH}")
    
    # Save a version with GPS columns only (for ML)
    gps_cols, _ = identify_gps_columns(df)
    if class_col and class_col not in gps_cols:
        gps_cols.append(class_col)
    
    gps_df = df[gps_cols]
    gps_output = f"{PROCESSED_PATH}dataset_gps_only.csv"
    gps_df.to_csv(gps_output, index=False)
    print(f" GPS-only dataset saved to: {gps_output}")
    print(f"   Shape: {gps_df.shape[0]:,} rows × {gps_df.shape[1]} columns")

# =============================================================================
# FUNCTION 11: save_cleaning_report()
# =============================================================================
def save_cleaning_report(before_shape, after_shape, removed_duplicates, 
                        removed_cols, class_col):
    """Save a summary report of cleaning"""
    print("\n[10] Saving cleaning report...")
    print("-" * 50)
    
    report = f"""
===========================================================
GPS SPOOFING DETECTION - DATA CLEANING REPORT
===========================================================
Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
Student: Usman Masih

1. DATASET SUMMARY
------------------
                    BEFORE          AFTER
Rows:              {before_shape[0]:8,}     {after_shape[0]:8,}
Columns:           {before_shape[1]:8}     {after_shape[1]:8}

2. CLEANING ACTIONS
-------------------
Duplicate rows removed: {removed_duplicates:,}
Columns removed:        {removed_cols}

3. CLASSIFICATION COLUMN
------------------------
Using: {class_col if class_col else 'None identified'}

===========================================================
"""
    
    report_path = f"{RESULTS_PATH}data_cleaning_report.txt"
    with open(report_path, 'w') as f:
        f.write(report)
    
    print(f" Report saved to: {report_path}")

# =============================================================================
# MAIN FUNCTION
# =============================================================================
def main():
    """Main function to orchestrate data cleaning"""
    
    print_header()
    
    # Step 1: Load data
    df = load_data(INPUT_PATH)
    if df is None:
        return
    
    before_shape = df.shape
    
    # Step 2: Remove duplicates
    df = remove_duplicates(df)
    removed_duplicates = before_shape[0] - df.shape[0]
    
    # Step 3: Analyze missing values
    missing_df = analyze_missing_values(df)
    
    # Step 4: Remove bad columns (≥50% missing)
    df = remove_bad_columns(df, missing_df, threshold=50)
    removed_cols = before_shape[1] - df.shape[1]
    
    # Step 5: Identify GPS columns
    gps_columns, other_columns = identify_gps_columns(df)
    
    # Step 6: Find classification column
    class_col = check_class_column(df)
    
    # Step 7: Handle missing values in GPS columns
    if gps_columns:
        df = handle_missing_values_in_gps(df, gps_columns)
    
    after_shape = df.shape
    
    # Step 8: Visualize results
    try:
        visualize_cleaning_results(before_shape, after_shape, 
                                  missing_df['Missing_Count'].sum(), 
                                  df.isnull().sum().sum())
    except Exception as e:
        print(f" Visualization error: {e}")
    
    # Step 9: Save cleaned data
    save_cleaned_data(df, class_col)
    
    # Step 10: Save report
    save_cleaning_report(before_shape, after_shape, removed_duplicates, 
                        removed_cols, class_col)
    
    # Final message
    print("\n" + "="*80)
    
    print("="*80)
    print("\n📌 Summary of  Work:")
    print(f"   ✓ Removed {removed_duplicates:,} duplicate rows")
    print(f"   ✓ Removed {removed_cols} columns with >50% missing values")
    print(f"   ✓ Kept {df.shape[1]} relevant columns")
    print(f"   ✓ Handled missing values in GPS columns")
    print(f"   ✓ Saved cleaned dataset ({df.shape[0]:,} rows × {df.shape[1]} columns)")
    
    print("\n📌 Output Files Created:")
    print(f"   • {PROCESSED_PATH}dataset_cleaned.csv")
    print(f"   • {PROCESSED_PATH}dataset_gps_only.csv")
    print(f"   • {RESULTS_PATH}missing_values_report.csv")
    print(f"   • {RESULTS_PATH}data_cleaning_report.txt")
    print(f"   • {FIGURES_PATH}cleaning_results.png")
    
    print("   • Feature correlation analysis")
    print("   • Train/test split (80/20)")
    print("   • Random Forest model training")
    print("   • F1 Score calculation")
    print("\n" + "="*80)

# =============================================================================
# RUN MAIN FUNCTION
# =============================================================================
if __name__ == "__main__":
    main()