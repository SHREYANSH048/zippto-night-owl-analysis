from pathlib import Path
import pandas as pd
import numpy as np
import plotly.express as px
import streamlit as st

st.set_page_config(page_title="Zippto Night Owl Dashboard", layout="wide")

DATA_DIR = Path(__file__).parent / "outputs"

@st.cache_data
def load_data():
    deliv = pd.read_parquet(DATA_DIR / "delivered_orders_clean.parquet")
    ref = pd.read_parquet(DATA_DIR / "refunds_clean.parquet")
    exp = pd.read_parquet(DATA_DIR / "experiment_users.parquet")
    deliv = deliv.merge(exp[["customer_id", "experiment_group"]], on="customer_id", how="left")
    deliv["hour_band"] = np.where(deliv["is_night"], "Night (00-04 IST)", "Day (04-24 IST)")
    return deliv, ref, exp

deliv, ref, exp = load_data()

st.title("Zippto Night Owl: Unit Economics & Experiment Dashboard")
st.caption("India AI Open · Round 2 · Cleaned delivered orders (IST) since launch (28 Sep 2026)")

# --- Sidebar Filters ---
st.sidebar.header("Filters")
only_launch = st.sidebar.checkbox("Since Launch Only (Week 9+)", value=True)
cities = sorted(deliv["city_clean"].dropna().unique())
sel_cities = st.sidebar.multiselect("City", cities, default=cities)
bands = ["Night (00-04 IST)", "Day (04-24 IST)"]
sel_bands = st.sidebar.multiselect("Hour Band", bands, default=bands)
groups = sorted(deliv["experiment_group"].dropna().unique())
sel_groups = st.sidebar.multiselect("Experiment Group", groups, default=groups)
weeks = sorted(deliv["week_num"].dropna().unique().tolist())
sel_weeks = st.sidebar.multiselect("Week #", weeks, default=weeks)

fdf = deliv[
    deliv["city_clean"].isin(sel_cities)
    & deliv["hour_band"].isin(sel_bands)
    & deliv["experiment_group"].isin(sel_groups)
    & deliv["week_num"].isin(sel_weeks)
].copy()
if only_launch:
    fdf = fdf[fdf["since_launch"]]

# --- KPI Cards ---
c1, c2, c3, c4, c5, c6 = st.columns(6)
n_orders = len(fdf)
gmv_sum = fdf["gmv"].sum()
aov = fdf["gmv"].mean() if n_orders else 0
margin_po = fdf["contribution_margin"].mean() if n_orders else 0
on_time_pct = fdf["on_time"].mean() * 100 if n_orders else 0
cust_cnt = fdf.groupby("customer_id")["order_id"].nunique()
repeat_pct = (cust_cnt >= 2).mean() * 100 if len(cust_cnt) else 0

c1.metric("Delivered Orders", f"{n_orders:,}")
c2.metric("Gross GMV", f"₹{gmv_sum:,.0f}")
c3.metric("AOV", f"₹{aov:,.2f}")
c4.metric("Margin / Order", f"₹{margin_po:,.2f}")
c5.metric("On-Time %", f"{on_time_pct:.1f}%")
c6.metric("Repeat Rate", f"{repeat_pct:.1f}%")

tab1, tab2, tab3, tab4 = st.tabs(["Unit Economics", "Experiment Readout", "Data Quality", "12 Questions"])

with tab1:
    st.subheader("Contribution Margin per Order: City × Hour Band")
    city_band = fdf.groupby(["city_clean", "hour_band"], as_index=False)["contribution_margin"].mean()
    fig1 = px.bar(
        city_band, x="city_clean", y="contribution_margin", color="hour_band",
        barmode="group", text_auto=".1f",
        labels={"city_clean": "City", "contribution_margin": "Margin / Order (₹)", "hour_band": "Band"},
    )
    fig1.add_hline(y=0, line_dash="dash", line_color="red")
    st.plotly_chart(fig1, width="stretch")

    st.subheader("Weekly Order Volume")
    wk = fdf.groupby(["week_num", "hour_band"], as_index=False)["order_id"].count()
    fig2 = px.line(wk, x="week_num", y="order_id", color="hour_band", markers=True,
                   labels={"week_num": "Week #", "order_id": "Delivered Orders", "hour_band": "Band"})
    st.plotly_chart(fig2, width="stretch")

with tab2:
    st.subheader("Free Delivery vs Control (Assigned Users)")
    exp_tbl = exp.groupby("experiment_group", as_index=False).agg(
        users=("customer_id", "count"),
        night_orders_per_user=("night_orders", "mean"),
        conversion_pct=("converted", lambda s: s.mean() * 100),
        night_gmv_per_user=("night_gmv", "mean"),
        night_margin_per_user=("night_margin", "mean"),
    )
    st.dataframe(exp_tbl, width="stretch")
    st.info("Free delivery lifted night orders/user by +14.86% (0.7467 vs 0.6501, p=1.66e-10), but deepened margin loss per user from -₹5.41 to -₹24.58.")

with tab3:
    st.subheader("Data Quality Audit Log (M1)")
    audit = pd.DataFrame([
    ["Exact duplicate rows", "1,133", "340,249", "339,116", "Dropped exact duplicates"],
    ["Cross-system duplicate order_id (app vs legacy_pos)", "2,569", "339,116", "336,547", "Kept canonical 'app' row"],
    ["UTC timestamps (legacy_pos 'Z')", "102,224", "340,249 raw", "All IST", "Converted UTC -> Asia/Kolkata before night bucketing"],
    ["Test orders (is_test=True)", "917", "Included", "Excluded", "Filtered out"],
    ["Refund rows (status=REFUNDED, -R suffix)", "10,086", "Negative GMV rows", "Netted separately", "Excluded from delivered count, netted in Q2 & Q9"],
    ["City spelling variants", "9 variants", "13 strings", "4 clean cities", "Normalized to Bengaluru, Mumbai, Gurugram, Hyderabad"],
], columns=["Issue", "Rows Affected", "Before", "After", "Fix Applied"])
    st.dataframe(audit, width="stretch")

with tab4:
    st.subheader("The 12 Business Questions (Answer Key)")
    q12 = pd.DataFrame([
        [1, "Delivered orders (all 16 weeks, cleaned)", "316,981"],
        [2, "Net GMV by city since launch (ranked)", "Bengaluru ₹32.12M | Mumbai ₹29.16M | Gurugram ₹17.01M | Hyderabad ₹16.81M"],
        [3, "Night share of orders since launch", "16.89% (29,343 / 173,726)"],
        [4, "AOV (GMV) since launch", "Night ₹475.08 | Day ₹575.30"],
        [5, "On-time % since launch", "Night 80.31% | Day 66.58%"],
        [6, "Contribution margin / order since launch", "Night -₹21.52 | Day +₹97.17"],
        [7, "Most negative city (night margin/order)", "Hyderabad (-₹52.14)"],
        [8, "Night repeat rate (2+ orders)", "85.72% (7,687 / 8,968)"],
        [9, "Refund rate (refunded GMV % of GMV)", "Night 3.71% | Day 1.66%"],
        [10, "Duplicate order rows removed", "3,702 (1,133 exact + 2,569 cross-system)"],
        [11, "Raw rows with UTC timestamps", "102,224"],
        [12, "Experiment night orders/user & lift", "Free Delivery 0.7467 vs Control 0.6501 (+14.86% lift)"],
    ], columns=["#", "Question", "Answer"])
    st.dataframe(q12, width="stretch")

    