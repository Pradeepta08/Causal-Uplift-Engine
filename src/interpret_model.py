import os
import joblib
import numpy as np
import pandas as pd
import shap
import matplotlib
matplotlib.use('Agg') # Safe headless backend
import matplotlib.pyplot as plt

def main():
    print("=" * 70)
    print(" PHASE 5: SHAP FEATURE IMPORTANCE & BUSINESS QUADRANTS")
    print("=" * 70)
    
    os.makedirs('reports/figures', exist_ok=True)
    
    # 1. Load Data and Champion Model
    print("\n[1/3] Loading champion model (S-Learner) and test data...")
    test = pd.read_csv('data/processed/test.csv')
    preds = pd.read_csv('data/processed/test_predictions.csv')
    
    # Drop target columns to match training features
    feature_cols = [c for c in test.columns if c not in ['treatment', 'target', 'target_spend']]
    X_test = test[feature_cols].copy()
    
    # The S-Learner requires the treatment column in the feature matrix
    X_test_s = X_test.copy()
    X_test_s['treatment'] = test['treatment'].values
    
    s_learner = joblib.load('models/s_learner.pkl')
    
    # 2. SHAP Analysis (Explainability)
    print("\n[2/3] Calculating SHAP values for feature importance...")
    # Use TreeExplainer for XGBoost models
    explainer = shap.TreeExplainer(s_learner)
    
    # For speed, we calculate SHAP on a random sample of 2000 test users
    X_sample = X_test_s.sample(n=min(2000, len(X_test_s)), random_state=42)
    shap_values = explainer.shap_values(X_sample)
    
    # Generate and save SHAP summary plot
    plt.figure(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, show=False)
    plt.title("SHAP Feature Importance (What drives conversion?)", fontsize=14, pad=15)
    plt.tight_layout()
    
    shap_path = 'reports/figures/shap_summary_plot.png'
    plt.savefig(shap_path, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"  ✓ SHAP summary plot saved to {shap_path}")
    
    # 3. Business Strategy: The 4 Quadrants
    print("\n[3/3] Segmenting customers into the 4 Marketing Quadrants...")
    
    # We use the Baseline model for base conversion probability (P(Buy | No Email))
    # and the S-Learner for incremental uplift (CATE)
    business_df = X_test.copy()
    business_df['Treatment_Received'] = test['treatment'].values
    business_df['Actual_Conversion'] = test['target'].values
    business_df['Base_Prob'] = preds['Baseline_Pred']
    business_df['Uplift_Score'] = preds['S_Learner_CATE']
    
    # Define thresholds
    uplift_threshold = 0.01  # +1% increase in conversion to be worth emailing
    base_prob_threshold = business_df['Base_Prob'].median() # Top 50% vs Bottom 50%
    
    # Assign Quadrants based on CATE and Baseline Probability
    conditions = [
        (business_df['Uplift_Score'] >= uplift_threshold),                                      # Persuadables
        (business_df['Uplift_Score'] < 0),                                                      # Sleeping Dogs
        (business_df['Uplift_Score'] >= 0) & (business_df['Base_Prob'] >= base_prob_threshold), # Sure Things
        (business_df['Uplift_Score'] >= 0) & (business_df['Base_Prob'] < base_prob_threshold)   # Lost Causes
    ]
    
    choices = ['1_Persuadables', '4_Sleeping_Dogs', '2_Sure_Things', '3_Lost_Causes']
    business_df['Marketing_Quadrant'] = np.select(conditions, choices, default='3_Lost_Causes')
    
    # Save Business Segments
    segments_path = 'data/processed/business_segments.csv'
    business_df.to_csv(segments_path, index=False)
    
    # Print Quadrant Distribution
    print("\nMarketing Quadrant Distribution in Test Set:")
    print("=" * 50)
    distribution = business_df['Marketing_Quadrant'].value_counts().sort_index()
    for quad, count in distribution.items():
        pct = (count / len(business_df)) * 100
        print(f"  {quad.ljust(20)}: {count} users ({pct:.1f}%)")
    print("=" * 50)
    print(f"\n Business segments successfully saved to {segments_path}")

if __name__ == '__main__':
    main()