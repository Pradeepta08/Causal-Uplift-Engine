import os
import time
import joblib
import re
import numpy as np
import pandas as pd
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMRegressor
from sklearn.linear_model import LogisticRegression

def main():
    start_time = time.time()
    print("=" * 70)
    print("🚀 PHASE 3: TRAINING COMPREHENSIVE CAUSAL UPLIFT SUITE (8 MODELS)")
    print("=" * 70)
    
    # 1. Ensure Directories Exist
    os.makedirs('models', exist_ok=True)
    os.makedirs('data/processed', exist_ok=True)
    os.makedirs('reports/metrics', exist_ok=True)

    # 2. Load Processed Train and Test Sets
    print("\n[1/10] Loading processed datasets...")
    train = pd.read_csv('data/processed/train.csv')
    test = pd.read_csv('data/processed/test.csv')

# --- FIX FOR LIGHTGBM ERROR ---
    # Strip all JSON-breaking special characters from column names
    train.columns = [re.sub(r'[\[\]<>{}:"\,$\(\)\- ]+', '_', col) for col in train.columns]
    test.columns = [re.sub(r'[\[\]<>{}:"\,$\(\)\- ]+', '_', col) for col in test.columns]

    drop_cols = ['treatment', 'target', 'target_spend']
    feature_cols = [c for c in train.columns if c not in drop_cols]

    X_train, T_train, y_train = train[feature_cols], train['treatment'].values, train['target'].values
    X_test, T_test, y_test = test[feature_cols], test['treatment'].values, test['target'].values

    # Output DataFrame for Master Evaluation
    results_df = pd.DataFrame({
        'treatment': T_test,
        'target': y_test
    })
    
    summary_metrics = []

    # Helper function to track training
    def log_model_complete(name, model_obj, save_path, t0):
        elapsed = round(time.time() - t0, 2)
        joblib.dump(model_obj, save_path)
        print(f"  ✓ {name} trained and saved to {save_path} ({elapsed}s)")
        summary_metrics.append({'Model': name, 'Artifact': save_path, 'Training_Time_Sec': elapsed})

    # Propensity Estimator (Used across multiple causal meta-learners)
    print("\n[2/10] Fitting Propensity Estimator P(T=1 | X)...")
    prop_model = LogisticRegression(max_iter=1000, random_state=42)
    prop_model.fit(X_train, T_train)
    # Clip propensity scores to prevent division by near-zero values
    e_train = np.clip(prop_model.predict_proba(X_train)[:, 1], 0.05, 0.95)
    e_test = np.clip(prop_model.predict_proba(X_test)[:, 1], 0.05, 0.95)
    joblib.dump(prop_model, 'models/propensity_model.pkl')

    # =========================================================================
    # MODEL 1: Standard Predictive Baseline (Non-Causal Benchmark)
    # =========================================================================
    print("\n[3/10] Training Model 1: Baseline Predictive XGBoost...")
    t0 = time.time()
    baseline = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss')
    baseline.fit(X_train, y_train)
    results_df['Baseline_Pred'] = baseline.predict_proba(X_test)[:, 1]
    log_model_complete("Baseline_XGBoost", baseline, 'models/baseline_xgb.pkl', t0)

    # =========================================================================
    # MODEL 2: S-Learner (Single Unified Model)
    # =========================================================================
    print("\n[4/10] Training Model 2: S-Learner...")
    t0 = time.time()
    X_train_s = X_train.copy()
    X_train_s['treatment'] = T_train
    s_learner = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss')
    s_learner.fit(X_train_s, y_train)

    X_test_t1 = X_test.copy()
    X_test_t1['treatment'] = 1
    X_test_t0 = X_test.copy()
    X_test_t0['treatment'] = 0

    results_df['S_Learner_CATE'] = s_learner.predict_proba(X_test_t1)[:, 1] - s_learner.predict_proba(X_test_t0)[:, 1]
    log_model_complete("S_Learner", s_learner, 'models/s_learner.pkl', t0)

    # =========================================================================
    # MODEL 3: T-Learner (Two Independent Models)
    # =========================================================================
    print("\n[5/10] Training Model 3: T-Learner...")
    t0 = time.time()
    t_m0 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss')
    t_m1 = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss')

    t_m0.fit(X_train[T_train == 0], y_train[T_train == 0])
    t_m1.fit(X_train[T_train == 1], y_train[T_train == 1])

    results_df['T_Learner_CATE'] = t_m1.predict_proba(X_test)[:, 1] - t_m0.predict_proba(X_test)[:, 1]
    log_model_complete("T_Learner", {'model_0': t_m0, 'model_1': t_m1}, 'models/t_learner.pkl', t0)

    # =========================================================================
    # MODEL 4: X-Learner (Crossover Counterfactual Imputation)
    # =========================================================================
    print("\n[6/10] Training Model 4: X-Learner...")
    t0 = time.time()
    # Step 1: Impute counterfactuals on training set using T-Learner
    mu0_pred_train = t_m0.predict_proba(X_train)[:, 1]
    mu1_pred_train = t_m1.predict_proba(X_train)[:, 1]

    D1_train = y_train[T_train == 1] - mu0_pred_train[T_train == 1]
    D0_train = mu1_pred_train[T_train == 0] - y_train[T_train == 0]

    # Step 2: Train effect estimators
    x_tau1 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
    x_tau0 = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)

    x_tau1.fit(X_train[T_train == 1], D1_train)
    x_tau0.fit(X_train[T_train == 0], D0_train)

    # Step 3: Predict combined CATE weighted by propensity score
    pred_tau1_test = x_tau1.predict(X_test)
    pred_tau0_test = x_tau0.predict(X_test)
    results_df['X_Learner_CATE'] = e_test * pred_tau0_test + (1.0 - e_test) * pred_tau1_test
    log_model_complete("X_Learner", {'tau_0': x_tau0, 'tau_1': x_tau1}, 'models/x_learner.pkl', t0)

    # =========================================================================
    # MODEL 5: R-Learner (Robinson Residualized Loss)
    # =========================================================================
    print("\n[7/10] Training Model 5: R-Learner...")
    t0 = time.time()
    # Step 1: Base outcome expectation m(X) = E[Y|X]
    base_outcome = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, eval_metric='logloss')
    base_outcome.fit(X_train, y_train)
    m_train = base_outcome.predict_proba(X_train)[:, 1]

    # Step 2: Calculate Residuals
    y_tilde = y_train - m_train
    t_tilde = T_train - e_train

    # Step 3: Objective transformation: pseudo-target and sample weights
    pseudo_target_r = y_tilde / np.where(np.abs(t_tilde) < 1e-4, 1e-4, t_tilde)
    sample_weights_r = t_tilde ** 2

    r_learner = XGBRegressor(n_estimators=80, max_depth=3, learning_rate=0.05, random_state=42)
    r_learner.fit(X_train, pseudo_target_r, sample_weight=sample_weights_r)

    results_df['R_Learner_CATE'] = r_learner.predict(X_test)
    log_model_complete("R_Learner", r_learner, 'models/r_learner.pkl', t0)

    # =========================================================================
    # MODEL 6: Doubly Robust (DR) Learner
    # =========================================================================
    print("\n[8/10] Training Model 6: Doubly Robust (DR) Learner...")
    t0 = time.time()
    # Construct Doubly Robust Pseudo-Target Gamma
    mu1_tr = t_m1.predict_proba(X_train)[:, 1]
    mu0_tr = t_m0.predict_proba(X_train)[:, 1]
    
    gamma = (mu1_tr - mu0_tr) + (T_train * (y_train - mu1_tr) / e_train) - ((1 - T_train) * (y_train - mu0_tr) / (1 - e_train))

    dr_learner = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    dr_learner.fit(X_train, gamma)

    results_df['DR_Learner_CATE'] = dr_learner.predict(X_test)
    log_model_complete("DR_Learner", dr_learner, 'models/dr_learner.pkl', t0)

    # =========================================================================
    # MODEL 7: Transformed Outcome Learner (Class Variable Transformation)
    # =========================================================================
    print("\n[9/10] Training Model 7: Transformed Outcome Learner...")
    t0 = time.time()
    z_target = (T_train * y_train / e_train) - ((1 - T_train) * y_train / (1 - e_train))

    trans_learner = XGBRegressor(n_estimators=100, max_depth=3, learning_rate=0.05, random_state=42)
    trans_learner.fit(X_train, z_target)

    results_df['TransformedOutcome_CATE'] = trans_learner.predict(X_test)
    log_model_complete("TransformedOutcome_Learner", trans_learner, 'models/transformed_outcome.pkl', t0)

    # =========================================================================
    # MODEL 8: LightGBM Causal Regressor
    # =========================================================================
    print("\n[10/10] Training Model 8: LightGBM Causal Regressor...")
    t0 = time.time()
    lgbm_causal = LGBMRegressor(n_estimators=100, max_depth=4, learning_rate=0.05, random_state=42, verbose=-1)
    lgbm_causal.fit(X_train, gamma)

    results_df['LightGBM_CATE'] = lgbm_causal.predict(X_test)
    log_model_complete("LightGBM_Causal", lgbm_causal, 'models/lgbm_causal.pkl', t0)

    # =========================================================================
    # Persist Unified Evaluation Outputs
    # =========================================================================
    results_path = 'data/processed/test_predictions.csv'
    results_df.to_csv(results_path, index=False)

    summary_df = pd.DataFrame(summary_metrics)
    summary_path = 'reports/metrics/model_training_summary.csv'
    summary_df.to_csv(summary_path, index=False)

    total_elapsed = round(time.time() - start_time, 2)
    print("\n" + "=" * 70)
    print(f"PHASE 3 FULL SUITE SUCCESSFULLY TRAINED IN {total_elapsed} SECONDS!")
    print(f"Predictions saved to: {results_path}")
    print(f"Artifact summary saved to: {summary_path}")
    print("=" * 70)
    print("\nFirst 3 rows of unified predictions dataset:")
    print(results_df.head(3))

if __name__ == '__main__':
    main()