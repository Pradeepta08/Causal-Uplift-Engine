import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg') # Non-interactive backend to save plots safely
import matplotlib.pyplot as plt

def calculate_qini_curve(df, score_col):
    """
    Computes the cumulative gain curve and Qini metric for a given uplift score.
    """
    # Sort customers descending by predicted uplift score
    d = df.sort_values(by=score_col, ascending=False).reset_index(drop=True)
    
    # Extract treatment, target, and population fractions
    n = len(d)
    treatment = d['treatment'].values
    target = d['target'].values
    
    n_t = np.sum(treatment == 1)
    n_c = np.sum(treatment == 0)
    
    if n_t == 0 or n_c == 0:
        return np.array([0]), np.array([0]), 0.0

    # Cumulative sums
    cum_t = np.cumsum(treatment)
    cum_c = np.cumsum(1 - treatment)
    cum_y_t = np.cumsum(target * treatment)
    cum_y_c = np.cumsum(target * (1 - treatment))
    
    # Qini curve formula: incremental gains of treatment vs control
    gain = cum_y_t - (cum_t / np.maximum(cum_c, 1)) * cum_y_c
    
    # Normalize x-axis as percentage of population targeted (0 to 1)
    population_fraction = np.arange(1, n + 1) / n
    
    # Prepend origin (0,0)
    population_fraction = np.insert(population_fraction, 0, 0.0)
    gain = np.insert(gain, 0, 0.0)
    
    # Calculate Area Under the Qini Curve (Qini AUC) safely using standard trapezoidal math
    qini_auc = np.sum(np.diff(population_fraction) * (gain[:-1] + gain[1:]) / 2)
    
    return population_fraction, gain, qini_auc

def main():
    print("=" * 70)
    print("📊 PHASE 4: CAUSAL MODEL EVALUATION & QINI CURVES")
    print("=" * 70)
    
    os.makedirs('reports/figures', exist_ok=True)
    os.makedirs('reports/metrics', exist_ok=True)
    
    # 1. Load predictions
    pred_path = 'data/processed/test_predictions.csv'
    if not os.path.exists(pred_path):
        print(f"❌ Error: {pred_path} not found. Please run Phase 3 training first!")
        return
        
    print("\n[1/3] Loading test prediction matrix...")
    df = pd.read_csv(pred_path)
    
    model_cols = [c for c in df.columns if c not in ['treatment', 'target']]
    print(f"Evaluating {len(model_cols)} models: {model_cols}")
    
    # 2. Compute Qini curves and scores for each model
    print("\n[2/3] Calculating Qini AUC scores and performance curves...")
    evaluation_results = []
    
    plt.figure(figsize=(10, 7))
    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b', '#e377c2', '#7f7f7f', '#bcbd22']
    
    for idx, col in enumerate(model_cols):
        pop, gain, auc_score = calculate_qini_curve(df, col)
        evaluation_results.append({'Model': col, 'Qini_AUC': round(auc_score, 4)})
        
        plt.plot(pop, gain, label=f"{col} (AUC: {auc_score:.2f})", color=colors[idx % len(colors)], linewidth=2)
        
    plt.plot([0, 1], [0, max([g[-1] for _, g, _ in [calculate_qini_curve(df, c) for c in model_cols]] or [1])], 
             linestyle='--', color='black', label='Random Policy', linewidth=1.5)
             
    plt.title('Causal Model Qini Curve Comparison (Uplift Performance)', fontsize=14, fontweight='bold', pad=15)
    plt.xlabel('Fraction of Population Targeted', fontsize=12)
    plt.ylabel('Cumulative Incremental Conversions (Gain)', fontsize=12)
    plt.legend(loc='upper left', frameon=True, fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    
    fig_path = 'reports/figures/qini_curve_comparison.png'
    plt.savefig(fig_path, dpi=300)
    print(f"  ✓ Qini evaluation plot saved to {fig_path}")
    plt.close()
    
    # 3. Compile and save summary leaderboard
    eval_df = pd.DataFrame(evaluation_results).sort_values(by='Qini_AUC', ascending=False).reset_index(drop=True)
    eval_path = 'reports/metrics/model_evaluation_leaderboard.csv'
    eval_df.to_csv(eval_path, index=False)
    
    print("\n[3/3] Model Tournament Leaderboard:")
    print("=" * 50)
    print(eval_df.to_string(index=False))
    print("=" * 50)
    print(f"\n Leaderboard successfully saved to {eval_path}")

if __name__ == '__main__':
    main()