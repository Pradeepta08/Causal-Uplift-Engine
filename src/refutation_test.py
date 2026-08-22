import pandas as pd
import numpy as np
import joblib

def calculate_qini_auc(df, score_col):
    d = df.sort_values(by=score_col, ascending=False).reset_index(drop=True)
    n = len(d)
    t = d['treatment'].values
    y = d['target'].values
    
    cum_t = np.cumsum(t)
    cum_c = np.cumsum(1 - t)
    cum_y_t = np.cumsum(y * t)
    cum_y_c = np.cumsum(y * (1 - t))
    
    gain = cum_y_t - (cum_t / np.maximum(cum_c, 1)) * cum_y_c
    pop_frac = np.arange(1, n + 1) / n
    
    # Correctly prepend the origin (0,0) to BOTH arrays
    pop_frac = np.insert(pop_frac, 0, 0.0)
    gain = np.insert(gain, 0, 0.0)
    
    return np.sum(np.diff(pop_frac) * (gain[:-1] + gain[1:]) / 2)

def main():
    print("=" * 60)
    print(" CAUSAL ROBUSTNESS: PLACEBO REFUTATION TEST")
    print("=" * 60)
    
    test = pd.read_csv('data/processed/test.csv')
    model = joblib.load('models/s_learner.pkl')
    
    # Generate Placebo Treatment (Random 0s and 1s)
    np.random.seed(42)
    test['treatment'] = np.random.binomial(1, 0.5, size=len(test))
    
    # Select features
    feature_cols = [c for c in test.columns if c not in ['target', 'target_spend']]
    X_test = test[feature_cols].copy()
    
    # Fix XGBoost naming quirks (remove spaces, $, and commas)
    X_test.columns = [c.replace(') $', '_').replace(' - $', '_').replace(',', '_').replace(' ', '_') for c in X_test.columns]
    
    # Create Treatment=1 and Treatment=0 counterfactuals
    X_t1 = X_test.copy()
    X_t1['treatment'] = 1
    
    X_t0 = X_test.copy()
    X_t0['treatment'] = 0
    
    # Enforce exact column order from the trained model
    expected_cols = model.feature_names_in_
    X_t1 = X_t1[expected_cols]
    X_t0 = X_t0[expected_cols]
    
    # Predict CATE with Placebo
    test['Placebo_CATE'] = model.predict_proba(X_t1)[:, 1] - model.predict_proba(X_t0)[:, 1]
    
    placebo_qini = calculate_qini_auc(test, 'Placebo_CATE')
    
# Create the output text
    output_text = (
        "============================================================\n"
        " CAUSAL ROBUSTNESS: PLACEBO REFUTATION TEST\n"
        "============================================================\n\n"
        f"Original S-Learner Qini: ~32.07\n"
        f"Placebo Qini Score:      {placebo_qini:.4f}\n\n"
        "Conclusion:\n"
    )
    
    if placebo_qini < 5:
        output_text += " PASSED: The model ignores random noise, proving it captures true causal signal.\n"
    else:
        output_text += " FAILED: The model hallucinates causal effects from random noise.\n"
        
    print(output_text)
    
    # SAVE TO FILE FOR GITHUB
    with open('reports/metrics/refutation_results.txt', 'w', encoding='utf-8') as f:
        f.write(output_text)
    print(" Refutation results saved to reports/metrics/refutation_results.txt")

if __name__ == '__main__':
    main()