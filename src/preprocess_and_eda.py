import os
import pandas as pd
import numpy as np

# Use 'Agg' to avoid headless environment issues
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

def calculate_smd(df, treatment_col, feature_cols):
    smd_list = []
    t1 = df[df[treatment_col] == 1]
    t0 = df[df[treatment_col] == 0]
    for col in feature_cols:
        mean_t = t1[col].mean()
        mean_c = t0[col].mean()
        var_t = t1[col].var()
        var_c = t0[col].var()
        denominator = ((var_t + var_c) / 2.0) ** 0.5
        smd = 0.0 if denominator == 0 else (mean_t - mean_c) / denominator
        smd_list.append({
            'Feature': col,
            'Mean_Treatment': mean_t,
            'Mean_Control': mean_c,
            'Var_Treatment': var_t,
            'Var_Control': var_c,
            'SMD': smd
        })
    return pd.DataFrame(smd_list)

def main():
    print("Starting Phase 2 Pipeline...")
    os.makedirs("data/processed", exist_ok=True)
    os.makedirs("reports/figures", exist_ok=True)
    os.makedirs("reports/metrics", exist_ok=True)
    os.makedirs("models", exist_ok=True)
    
    # a. Load Data & Define Variables
    print("Loading raw data...")
    df = pd.read_csv("data/raw/hillstrom_uplift.csv")
    
    df['treatment'] = df['segment'].apply(lambda x: 1 if x in ['Womens E-Mail', 'Mens E-Mail'] else 0)
    df['target'] = df['conversion']
    df['target_spend'] = df['spend']
    
    # b. Feature Preprocessing (Formatting for ML)
    print("Preprocessing features...")
    categorical_cols = ['zip_code', 'channel', 'history_segment']
    numeric_cols = ['recency', 'history', 'mens', 'womens', 'newbie']
    
    df_num = df[numeric_cols].copy()
    df_cat = pd.get_dummies(df[categorical_cols], columns=categorical_cols, dtype=int)
    df_processed = pd.concat([df_num, df_cat, df[['treatment', 'target', 'target_spend']]], axis=1)
    
    feature_cols = [col for col in df_processed.columns if col not in ['treatment', 'target', 'target_spend']]
    
    # c. Causal Diagnostic 1: Covariate Balance
    print("Calculating SMD...")
    smd_df = calculate_smd(df_processed, 'treatment', feature_cols)
    smd_df.to_csv("reports/metrics/smd_results.csv", index=False)
    
    # d. Causal Diagnostic 2: Propensity Score Overlap
    print("Fitting Propensity Score Logistic Regression...")
    X = df_processed[feature_cols]
    y_treatment = df_processed['treatment']
    
    lr = LogisticRegression(max_iter=1000, random_state=42)
    lr.fit(X, y_treatment)
    
    propensity_scores = lr.predict_proba(X)[:, 1]
    df_processed['propensity_score'] = propensity_scores
    
    print("Generating Propensity Score Overlap plot...")
    plt.figure(figsize=(10, 6), dpi=300)
    sns.kdeplot(data=df_processed[df_processed['treatment'] == 1], x='propensity_score', label='Treatment (Email)', fill=True, alpha=0.4, color='royalblue')
    sns.kdeplot(data=df_processed[df_processed['treatment'] == 0], x='propensity_score', label='Control (No Email)', fill=True, alpha=0.4, color='darkorange')
    plt.title('Propensity Score Overlap (Positivity Assumption Check)')
    plt.xlabel('Propensity Score')
    plt.ylabel('Density')
    plt.grid(True, linestyle='--', alpha=0.5)
    plt.legend()
    plt.tight_layout()
    plt.savefig('reports/figures/propensity_overlap.png', dpi=300)
    plt.close()
    
    # e. Baseline Empirical Metrics (ATE)
    print("Calculating baseline metrics...")
    t_group = df_processed[df_processed['treatment'] == 1]
    c_group = df_processed[df_processed['treatment'] == 0]
    
    t_rate = t_group['target'].mean()
    c_rate = c_group['target'].mean()
    ate = t_rate - c_rate
    
    summary = (
        "=========================================\n"
        "Baseline Empirical Metrics (EDA Summary)\n"
        "=========================================\n"
        f"Treatment Conversion Rate: {t_rate:.6f}\n"
        f"Control Conversion Rate:   {c_rate:.6f}\n"
        f"Empirical ATE:            {ate:.6f}\n\n"
        "Sample Counts:\n"
        f"Treatment Group Size:      {len(t_group)}\n"
        f"Control Group Size:        {len(c_group)}\n"
    )
    with open('reports/metrics/eda_summary.txt', 'w') as f:
        f.write(summary)
    
    # f. Data Splitting
    print("Splitting data (80/20)...")
    df_processed['strat_col'] = df_processed['treatment'].astype(str) + "_" + df_processed['target'].astype(str)
    
    train_df, test_df = train_test_split(
        df_processed,
        test_size=0.2,
        stratify=df_processed['strat_col'],
        random_state=42
    )
    
    train_df = train_df.drop(columns=['strat_col'])
    test_df = test_df.drop(columns=['strat_col'])
    
    train_df.to_csv("data/processed/train.csv", index=False)
    test_df.to_csv("data/processed/test.csv", index=False)
    
    print(f"\nCompleted! Empirical ATE: {ate:.6f}")

if __name__ == "__main__":
    main()
