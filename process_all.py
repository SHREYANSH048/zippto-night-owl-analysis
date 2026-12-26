import json
from pathlib import Path
import numpy as np
import pandas as pd

RAW_DIR = Path(r"D:\NEW Project\1797833337810-zippto_night_owl_v1.1")
OUT_DIR = Path(r"D:\NEW Project\zippto_night_owl\data\clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

orders_raw = pd.read_csv(RAW_DIR / "orders.csv")
customers = pd.read_csv(RAW_DIR / "customers.csv")
exp_assign = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
riders = pd.read_csv(RAW_DIR / "riders.csv")
stores = pd.read_csv(RAW_DIR / "stores.csv")
rider_costs = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
cost_sheet = json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))

# --- 1. EXACT DUPLICATES & DUPLICATE ORDER_ID INSPECTION ---
exact_dups = int(orders_raw.duplicated().sum())
df = orders_raw.drop_duplicates().copy()

# Inspect remaining duplicate order_ids after removing exact duplicates
dup_oid_mask = df.duplicated(subset=["order_id"], keep=False)
print("Duplicate order_id rows BEFORE exact dedup:", int(orders_raw.duplicated(subset=["order_id"]).sum()))
print("Duplicate order_id rows AFTER exact dedup:", int(df.duplicated(subset=["order_id"]).sum()))
print("Sample duplicate order_ids:")
print(df[dup_oid_mask].sort_values(["order_id", "status"]).head(10).to_string())

# Also check if there are duplicate (order_id, status) rows
dup_oid_status = int(df.duplicated(subset=["order_id", "status"]).sum())
print("Duplicate (order_id, status) rows after exact dedup:", dup_oid_status)

# --- 2. TIMESTAMPS: UTC -> IST vs IST ---
has_z = df["created_at"].astype(str).str.endswith("Z")
utc_raw_count = int(orders_raw["created_at"].astype(str).str.endswith("Z").sum())

ts_ist = pd.Series(index=df.index, dtype="datetime64[ns, Asia/Kolkata]")
ts_ist.loc[has_z] = pd.to_datetime(df.loc[has_z, "created_at"], utc=True).dt.tz_convert("Asia/Kolkata")
ts_ist.loc[~has_z] = pd.to_datetime(df.loc[~has_z, "created_at"]).dt.tz_localize("Asia/Kolkata")

df["created_at_ist"] = ts_ist
df["hour_ist"] = df["created_at_ist"].dt.hour
df["date_ist"] = df["created_at_ist"].dt.date
df["is_night"] = (df["hour_ist"] >= 0) & (df["hour_ist"] < 4)

launch_ts = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
df["since_launch"] = df["created_at_ist"] >= launch_ts

week1_start = pd.Timestamp("2026-08-03 00:00:00", tz="Asia/Kolkata")
df["week_num"] = ((df["created_at_ist"] - week1_start).dt.total_seconds() // (7 * 86400)).astype("Int64") + 1

# --- 3. CITY NORMALIZATION ---
city_map = {
    "bengaluru": "Bengaluru",
    "bangalore": "Bengaluru",
    "blr": "Bengaluru",
    "mumbai": "Mumbai",
    "bombay": "Mumbai",
    "delhi": "Delhi",
    "new delhi": "Delhi",
    "ncr": "Delhi",
    "gurugram": "Gurugram",
    "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad",
    "hyd": "Hyderabad",
}
df["city_clean"] = (
    df["city"].astype(str).str.strip().str.lower().map(city_map)
    .fillna(df["city"].astype(str).str.strip().str.title())
)

# --- 4. TEST ORDERS, REFUNDS & DELIVERED ORDERS ---
is_test_mask = df["is_test"].astype(str).str.lower().isin(["true", "1", "yes"])
non_test = df[~is_test_mask].copy()

print("\nRefund rows GMV summary:")
refunds_all = non_test[non_test["status"].astype(str).str.upper() == "REFUNDED"].copy()
print("Total REFUNDED rows (non-test, after exact dedup):", len(refunds_all))
print(refunds_all[["gmv", "discount", "delivery_fee"]].describe().to_string())

delivered_all = non_test[non_test["status"].astype(str).str.upper() == "DELIVERED"].copy()
print("Delivered rows (non-test, after exact dedup):", len(delivered_all))
print("Duplicate order_ids inside delivered_all:", int(delivered_all.duplicated(subset=["order_id"]).sum()))

# --- 5. UNIT ECONOMICS & NIGHT STORE COST ---
rc_map = dict(zip(rider_costs["hour"], rider_costs["rider_cost_per_order"]))
delivered_all["rider_cost"] = delivered_all["hour_ist"].map(rc_map).astype(float)
delivered_all["packaging_cost"] = float(cost_sheet["packaging_cost_per_order"])
delivered_all["net_revenue_ex_store"] = (
    float(cost_sheet["gross_margin_on_goods"]) * (delivered_all["gmv"] - delivered_all["discount"])
    + delivered_all["delivery_fee"]
)
delivered_all["on_time"] = delivered_all["delivered_minutes"] <= delivered_all["promised_minutes"]

night_store_rate = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
night_enabled_stores = stores[stores["night_enabled"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()

# Every calendar night date_ist >= 2026-09-28 present in the post-launch window
launch_dates = sorted([d for d in df["date_ist"].dropna().unique() if pd.Timestamp(d, tz="Asia/Kolkata") >= launch_ts])

night_deliv = delivered_all[delivered_all["since_launch"] & delivered_all["is_night"]]
store_night_counts = (
    night_deliv.groupby(["store_id", "date_ist"], dropna=False)
    .size()
    .rename("night_orders_on_store_night")
    .reset_index()
)

grid = pd.MultiIndex.from_product(
    [night_enabled_stores["store_id"], launch_dates],
    names=["store_id", "date_ist"],
).to_frame(index=False)
grid = grid.merge(night_enabled_stores[["store_id", "city"]], on="store_id", how="left")
grid = grid.merge(store_night_counts, on=["store_id", "date_ist"], how="left")
grid["night_orders_on_store_night"] = grid["night_orders_on_store_night"].fillna(0).astype(int)
grid["store_night_cost_total"] = night_store_rate
grid["allocated_cost_per_night_order"] = np.where(
    grid["night_orders_on_store_night"] > 0,
    grid["store_night_cost_total"] / grid["night_orders_on_store_night"],
    0.0,
)

sn_cost_map = dict(zip(zip(grid["store_id"], grid["date_ist"]), grid["allocated_cost_per_night_order"]))
delivered_all["night_store_cost_allocated"] = 0.0
night_mask = delivered_all["since_launch"] & delivered_all["is_night"]
delivered_all.loc[night_mask, "night_store_cost_allocated"] = [
    sn_cost_map.get((s, d), 0.0)
    for s, d in zip(delivered_all.loc[night_mask, "store_id"], delivered_all.loc[night_mask, "date_ist"])
]
delivered_all["contribution_margin"] = (
    delivered_all["net_revenue_ex_store"]
    - delivered_all["rider_cost"]
    - delivered_all["packaging_cost"]
    - delivered_all["night_store_cost_allocated"]
)

# --- PRINT ALL 12 ANSWERS ---
print("\n=== ANSWERS PREVIEW (Q1 - Q12) ===")
# Q1
print("Q1 - Delivered orders (all 16 weeks):", len(delivered_all))

# Q2: Net GMV (GMV minus refunds) by city since launch, ranked
deliv_launch = delivered_all[delivered_all["since_launch"]]
ref_launch = refunds_all[refunds_all["created_at_ist"] >= launch_ts] if "created_at_ist" in refunds_all.columns else pd.DataFrame()
# Use clean city for refunds too
refunds_all["city_clean"] = (
    refunds_all["city"].astype(str).str.strip().str.lower().map(city_map)
    .fillna(refunds_all["city"].astype(str).str.strip().str.title())
)
refunds_all["created_at_ist"] = ts_ist.loc[refunds_all.index]
refunds_all["hour_ist"] = refunds_all["created_at_ist"].dt.hour
refunds_all["is_night"] = (refunds_all["hour_ist"] >= 0) & (refunds_all["hour_ist"] < 4)
refunds_all["since_launch"] = refunds_all["created_at_ist"] >= launch_ts
ref_launch = refunds_all[refunds_all["since_launch"]]

gmv_by_city = deliv_launch.groupby("city_clean")["gmv"].sum()
# Refund rows have negative gmv; subtracting refunds means gmv + ref_gmv (or gmv - abs(ref_gmv))
ref_by_city = ref_launch.groupby("city_clean")["gmv"].sum()
net_gmv_city = pd.DataFrame({
    "gross_gmv": gmv_by_city,
    "refund_rows_gmv_sum": ref_by_city,
}).fillna(0.0)
net_gmv_city["net_gmv_if_ref_negative"] = net_gmv_city["gross_gmv"] + net_gmv_city["refund_rows_gmv_sum"]
net_gmv_city["net_gmv_if_ref_positive"] = net_gmv_city["gross_gmv"] - net_gmv_city["refund_rows_gmv_sum"].abs()
print("\nQ2 - Net GMV by city since launch:\n", net_gmv_city.sort_values("net_gmv_if_ref_negative", ascending=False).to_string())

# Q3
night_share = deliv_launch["is_night"].mean() * 100
print(f"\nQ3 - Night share of orders since launch: {night_share:.4f}% ({deliv_launch['is_night'].sum()} / {len(deliv_launch)})")

# Q4
print("\nQ4 - AOV (GMV) since launch (Night vs Day):")
print(deliv_launch.groupby("is_night")["gmv"].agg(["count", "mean"]))

# Q5
print("\nQ5 - On-time % since launch (Night vs Day):")
print(deliv_launch.groupby("is_night")["on_time"].mean() * 100)

# Q6
print("\nQ6 - Contribution margin per order since launch (Night vs Day):")
print(deliv_launch.groupby("is_night")["contribution_margin"].mean())

# Q7
night_launch = deliv_launch[deliv_launch["is_night"]]
print("\nQ7 - Contribution margin per NIGHT order by city:")
print(night_launch.groupby("city_clean")["contribution_margin"].agg(["count", "mean"]).sort_values("mean"))

# Q8
cust_night_cnt = night_launch.groupby("customer_id")["order_id"].nunique()
repeat_rate = (cust_night_cnt >= 2).mean() * 100
print(f"\nQ8 - Night repeat rate: {repeat_rate:.4f}% ({(cust_night_cnt >= 2).sum()} / {len(cust_night_cnt)})")

# Q9
print("\nQ9 - Refund rate (refunded GMV as % of GMV) since launch (Night vs Day):")
gmv_nd = deliv_launch.groupby("is_night")["gmv"].sum()
ref_nd_abs = ref_launch.groupby("is_night")["gmv"].sum().abs().reindex(gmv_nd.index, fill_value=0.0)
print((ref_nd_abs / gmv_nd) * 100)

# Q10 & Q11
print("\nQ10 - Exact duplicate order rows removed:", exact_dups)
print("Q11 - Raw rows with timestamps in UTC:", utc_raw_count)

# Q12
exp_merged = exp_assign.merge(
    night_launch.groupby("customer_id")["order_id"].nunique().rename("night_orders"),
    on="customer_id",
    how="left",
)
exp_merged["night_orders"] = exp_merged["night_orders"].fillna(0)
exp_summary = exp_merged.groupby("experiment_group")["night_orders"].agg(["count", "sum", "mean"])
print("\nQ12 - Experiment night orders per assigned user:\n", exp_summary.to_string())
if {"free_delivery", "control"}.issubset(exp_summary.index):
    fd_mean = exp_summary.loc["free_delivery", "mean"]
    ct_mean = exp_summary.loc["control", "mean"]
    lift = ((fd_mean - ct_mean) / ct_mean) * 100 if ct_mean else np.nan
    print(f"Lift (%): {lift:.4f}%")

delivered_all.to_parquet(OUT_DIR / "delivered_orders_clean.parquet", index=False)
refunds_all.to_parquet(OUT_DIR / "refunds_clean.parquet", index=False)
grid.to_csv(OUT_DIR / "store_nights_grid.csv", index=False)