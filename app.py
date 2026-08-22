import streamlit as st
import pandas as pd

st.set_page_config(page_title="Causal AI ROI Simulator", layout="wide")

st.title(" Causal AI Marketing Simulator")
st.markdown("Adjust the economic parameters below to see how Causal Targeting out-performs Blanket Marketing in real-time.")

@st.cache_data
def load_data():
    return pd.read_csv('data/processed/business_segments.csv')

df = load_data()
base_cr = df[df['Treatment_Received'] == 0]['Actual_Conversion'].mean()
treated_cr = df[df['Treatment_Received'] == 1]['Actual_Conversion'].mean()

st.sidebar.header("Campaign Economics")
margin = st.sidebar.slider("Margin per Conversion ($)", 5.0, 50.0, 15.0, step=1.0)
cost = st.sidebar.slider("Cost per Email Sent ($)", 0.05, 1.00, 0.15, step=0.01)

# Calculations
def calc_metrics(segment_df, cr):
    emails = len(segment_df)
    conversions = emails * cr
    gross = conversions * margin
    total_cost = emails * cost
    net_profit = gross - total_cost
    roi = (net_profit / total_cost) * 100 if total_cost > 0 else 0
    return emails, total_cost, net_profit, roi

# Blanket Strategy
blanket_emails, blanket_cost, blanket_profit, blanket_roi = calc_metrics(df, treated_cr)
blanket_organic = (len(df) * base_cr) * margin
blanket_incremental = blanket_profit - blanket_organic

# Causal Strategy
persuadables = df[df['Marketing_Quadrant'] == '1_Persuadables']
causal_cr = base_cr + persuadables['Uplift_Score'].mean()
causal_emails, causal_cost, causal_profit, causal_roi = calc_metrics(persuadables, causal_cr)
causal_organic = (len(persuadables) * base_cr) * margin
causal_incremental = causal_profit - causal_organic

col1, col2 = st.columns(2)
with col1:
    st.subheader("Strategy 1: Blanket Email All")
    st.metric("Emails Sent", f"{blanket_emails:,}")
    st.metric("Total Cost", f"${blanket_cost:,.2f}")
    st.metric("Incremental Profit", f"${blanket_incremental:,.2f}")
    st.metric("Campaign ROI", f"{blanket_roi:.1f}%")

with col2:
    st.subheader("Strategy 2: Target Persuadables Only ($\hat{\\tau}$)")
    st.metric("Emails Sent", f"{causal_emails:,}")
    st.metric("Total Cost", f"${causal_cost:,.2f}")
    st.metric("Incremental Profit", f"${causal_incremental:,.2f}")
    st.metric("Campaign ROI", f"{causal_roi:.1f}%")

st.markdown("---")
st.subheader("Customer Segmentation Quadrants")
st.bar_chart(df['Marketing_Quadrant'].value_counts())