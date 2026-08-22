import pandas as pd
import numpy as np

def calculate_campaign_metrics(targeted_users, conversion_rate, margin_per_conversion, cost_per_contact):
    """Calculates revenue, cost, profit, and ROI for a given marketing campaign."""
    n_targeted = len(targeted_users)
    expected_conversions = n_targeted * conversion_rate
    
    gross_revenue = expected_conversions * margin_per_conversion
    total_cost = n_targeted * cost_per_contact
    net_profit = gross_revenue - total_cost
    
    roi = (net_profit / total_cost) * 100 if total_cost > 0 else 0
    
    return n_targeted, expected_conversions, total_cost, net_profit, roi

def main():
    print("=" * 70)
    print(" PHASE 6: FINANCIAL IMPACT & ROI SIMULATION")
    print("=" * 70)
    
    # 1. Load the Segmented Business Data
    df = pd.read_csv('data/processed/business_segments.csv')
    total_users = len(df)
    
    # 2. Define Campaign Economics (Realistic E-commerce assumptions)
    MARGIN_PER_CONVERSION = 15.00  # $15 profit when someone buys
    COST_PER_EMAIL = 0.15          # $0.15 cost to send email (platform/creative costs)
    
    print(f"Simulation Economics:")
    print(f"  - Margin per conversion: ${MARGIN_PER_CONVERSION}")
    print(f"  - Cost per email sent:   ${COST_PER_EMAIL}")
    print(f"  - Total test population: {total_users:,} users\n")
    
    # Extract empirical conversion rates from our RCT data to keep it grounded in reality
    # Baseline conversion rate (Control group)
    base_cr = df[df['Treatment_Received'] == 0]['Actual_Conversion'].mean()
    # Treated conversion rate (Treatment group)
    treated_cr = df[df['Treatment_Received'] == 1]['Actual_Conversion'].mean()
    
    results = []
    
    # --- STRATEGY 1: BLANKET CAMPAIGN (Email Everyone) ---
    n_blanket, conv_blanket, cost_blanket, profit_blanket, roi_blanket = calculate_campaign_metrics(
        targeted_users=df, 
        conversion_rate=treated_cr, 
        margin_per_conversion=MARGIN_PER_CONVERSION, 
        cost_per_contact=COST_PER_EMAIL
    )
    # True net profit subtracts what we would have made doing nothing (organic baseline)
    organic_profit = (total_users * base_cr) * MARGIN_PER_CONVERSION
    incremental_profit_blanket = profit_blanket - organic_profit
    
    results.append({
        'Strategy': '1. Blanket (Email All)',
        'Emails Sent': n_blanket,
        'Total Cost ($)': f"${cost_blanket:,.2f}",
        'Incr. Profit ($)': f"${incremental_profit_blanket:,.2f}",
        'ROI (%)': f"{roi_blanket:.1f}%"
    })
    
    # --- STRATEGY 2: RANDOM 20% (Budget Constrained) ---
    random_subset = df.sample(frac=0.20, random_state=42)
    n_rand, conv_rand, cost_rand, profit_rand, roi_rand = calculate_campaign_metrics(
        targeted_users=random_subset, 
        conversion_rate=treated_cr, 
        margin_per_conversion=MARGIN_PER_CONVERSION, 
        cost_per_contact=COST_PER_EMAIL
    )
    organic_profit_rand = (len(random_subset) * base_cr) * MARGIN_PER_CONVERSION
    incremental_profit_rand = profit_rand - organic_profit_rand
    
    results.append({
        'Strategy': '2. Random Targeting (20%)',
        'Emails Sent': n_rand,
        'Total Cost ($)': f"${cost_rand:,.2f}",
        'Incr. Profit ($)': f"${incremental_profit_rand:,.2f}",
        'ROI (%)': f"{roi_rand:.1f}%"
    })
    
    # --- STRATEGY 3: CAUSAL AI TARGETING (Persuadables Only) ---
    persuadables = df[df['Marketing_Quadrant'] == '1_Persuadables']
    
    # The conversion rate for persuadables is the base rate + their average predicted uplift
    causal_cr = base_cr + persuadables['Uplift_Score'].mean()
    
    n_causal, conv_causal, cost_causal, profit_causal, roi_causal = calculate_campaign_metrics(
        targeted_users=persuadables, 
        conversion_rate=causal_cr, 
        margin_per_conversion=MARGIN_PER_CONVERSION, 
        cost_per_contact=COST_PER_EMAIL
    )
    organic_profit_causal = (len(persuadables) * base_cr) * MARGIN_PER_CONVERSION
    incremental_profit_causal = profit_causal - organic_profit_causal
    
    results.append({
        'Strategy': '3. Causal AI (Persuadables)',
        'Emails Sent': n_causal,
        'Total Cost ($)': f"${cost_causal:,.2f}",
        'Incr. Profit ($)': f"${incremental_profit_causal:,.2f}",
        'ROI (%)': f"{roi_causal:.1f}%"
    })
    
    # 3. Print the Final Financial Leaderboard
    results_df = pd.DataFrame(results)
    
    print(" FINAL CAMPAIGN FINANCIAL BACKTEST:")
    print("-" * 75)
    print(results_df.to_string(index=False))
    print("-" * 75)
    
    # Calculate exact ROI Lift
    roi_lift = ((roi_causal - roi_blanket) / roi_blanket) * 100
    print(f"\n BUSINESS IMPACT:")
    print(f"By switching from Blanket Marketing to Causal AI Targeting,")
    print(f"the campaign ROI increased by {roi_lift:,.1f}% while slashing marketing costs!")
    
    # Save results
    results_df.to_csv('reports/metrics/financial_simulation_results.csv', index=False)

if __name__ == '__main__':
    main()