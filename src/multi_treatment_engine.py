import os
import joblib
import numpy as np
import pandas as pd
from xgboost import XGBClassifier

def main():
    print("=" * 70)
    print(" MULTI-TREATMENT CAUSAL POLICY ALLOCATION ENGINE")
    print("=" * 70)
    
    # 1. Load Data with Automatic Path Fallbacks
    raw_path_short = 'data/raw/hillstrom_raw.csv'
    raw_path_long = 'data/raw/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv'
    url = "http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv"
    
    if os.path.exists(raw_path_short):
        df = pd.read_csv(raw_path_short)
    elif os.path.exists(raw_path_long):
        df = pd.read_csv(raw_path_long)
    else:
        print("  Downloading Hillstrom dataset...")
        df = pd.read_csv(url)
        os.makedirs('data/raw', exist_ok=True)
        df.to_csv(raw_path_short, index=False)
    
    # Target variable
    y = df['conversion'].values
    
    # Multi-arm indicator: 0 = Control, 1 = Mens, 2 = Womens
    treatment_map = {'No E-Mail': 0, 'Mens E-Mail': 1, 'Womens E-Mail': 2}
    t = df['segment'].map(treatment_map).values
    
    # Feature processing
    df_features = df.drop(columns=['segment', 'conversion', 'spend'])
    df_encoded = pd.get_dummies(df_features, drop_first=True)
    
    # Clean feature names for XGBoost compatibility
    df_encoded.columns = [
        c.replace(') $', '_').replace(' - $', '_').replace(',', '_').replace(' ', '_').replace('$', '')
        for c in df_encoded.columns
    ]
    
    # 2. Fit Multi-Arm S-Learner
    X = df_encoded.copy()
    X['treatment_arm'] = t
    
    print("\n[1/3] Training Multi-Arm Causal S-Learner...")
    multi_s_learner = XGBClassifier(
        n_estimators=100,
        max_depth=4,
        learning_rate=0.05,
        random_state=42,
        eval_metric='logloss'
    )
    multi_s_learner.fit(X, y)
    
    # Save Model Artifact
    os.makedirs('models', exist_ok=True)
    joblib.dump(multi_s_learner, 'models/multi_treatment_s_learner.pkl')
    print("  ✓ Saved model artifact to models/multi_treatment_s_learner.pkl")
    
    # 3. Counterfactual Predictions for Every Arm
    print("\n[2/3] Simulating Counterfactual Interventions...")
    X_control = df_encoded.copy(); X_control['treatment_arm'] = 0
    X_mens = df_encoded.copy();    X_mens['treatment_arm'] = 1
    X_womens = df_encoded.copy();  X_womens['treatment_arm'] = 2
    
    # Predicted purchase probabilities under each counterfactual scenario
    p_control = multi_s_learner.predict_proba(X_control)[:, 1]
    p_mens = multi_s_learner.predict_proba(X_mens)[:, 1]
    p_womens = multi_s_learner.predict_proba(X_womens)[:, 1]
    
    # Compute Individual Treatment Effects (CATE) relative to holdout baseline
    cate_mens = p_mens - p_control
    cate_womens = p_womens - p_control
    
    # 4. Optimal Policy Allocation
    print("\n[3/3] Deriving Optimal Individual Causal Policies...")
    results = df_encoded.copy()
    results['Actual_Segment'] = df['segment'].values
    results['Actual_Conversion'] = y
    results['tau_mens'] = cate_mens
    results['tau_womens'] = cate_womens
    
    # Decision logic: select the treatment arm yielding the highest positive uplift
    best_action = []
    max_tau = []
    
    for tm, tw in zip(cate_mens, cate_womens):
        if tm <= 0 and tw <= 0:
            best_action.append('Holdout (No E-Mail)')
            max_tau.append(0.0)
        elif tm >= tw:
            best_action.append('Send Mens E-Mail')
            max_tau.append(tm)
        else:
            best_action.append('Send Womens E-Mail')
            max_tau.append(tw)
            
    results['Optimal_Campaign'] = best_action
    results['Max_Incremental_Uplift'] = max_tau
    
    # Save Multi-Treatment Policy Output
    os.makedirs('data/processed', exist_ok=True)
    results_path = 'data/processed/multi_treatment_policy.csv'
    results.to_csv(results_path, index=False)
    
    # Display Distribution
    print("\nMulti-Treatment Optimal Policy Allocation:")
    print("-" * 55)
    distribution = results['Optimal_Campaign'].value_counts()
    for campaign, count in distribution.items():
        pct = (count / len(results)) * 100
        print(f"  {campaign.ljust(25)}: {count:,} users ({pct:.2f}%)")
    print("-" * 55)
    print(f" Policy decisions saved to {results_path}")

if __name__ == '__main__':
    main()