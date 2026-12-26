import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

RAW_DIR = Path(r"D:\NEW Project\1797833337810-zippto_night_owl_v1.1")
OUT_DIR = Path(r"D:\NEW Project\zippto_night_owl\outputs")
OUT_DIR.mkdir(parents=True, exist_ok=True)

orders_raw = pd.read_csv(RAW_DIR / "orders.csv")
customers = pd.read_csv(RAW_DIR / "customers.csv")
exp_assign = pd.read_csv(RAW_DIR / "experiment_assignment.csv")
riders = pd.read_csv(RAW_DIR / "riders.csv")
stores = pd.read_csv(RAW_DIR / "stores.csv")
rider_costs = pd.read_csv(RAW_DIR / "cost_rider_by_hour.csv")
cost_sheet = json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))

# Check if any REFUNDED rows share order_id with DELIVERED rows
deliv_oids = set(orders_raw.loc[orders_raw["status"] == "DELIVERED", "order_id"])
ref_oids = set(orders_raw.loc[orders_raw["status"] == "REFUNDED", "order_id"])
print("Overlap between DELIVERED order_ids and REFUNDED order_ids:", len(deliv_oids & ref_oids))
print("Sample REFUNDED rows:")
print(orders_raw[orders_raw["status"] == "REFUNDED"].head(5).to_string())

# Deduplication counts:
exact_dups = int(orders_raw.duplicated().sum())
after_exact = orders_raw.drop_duplicates().copy()
oid_dups_after_exact = int(after_exact.duplicated(subset=["order_id"]).sum())
total_dup_order_rows = exact_dups + oid_dups_after_exact
print(f"\nDedup breakdown -> exact: {exact_dups}, cross-system order_id after exact: {oid_dups_after_exact}, total: {total_dup_order_rows}")

# Prefer 'app' over 'legacy_pos' when deduplicating by order_id
after_exact["_src_prio"] = np.where(after_exact["source_system"] == "app", 0, 1)
deduped = (
    after_exact.sort_values(["order_id", "_src_prio"])
    .drop_duplicates(subset=["order_id"], keep="first")
    .drop(columns=["_src_prio"])
    .copy()
)

# Parse timestamps -> IST
has_z = deduped["created_at"].astype(str).str.endswith("Z")
utc_raw_count = int(orders_raw["created_at"].astype(str).str.endswith("Z").sum())

ts_ist = pd.Series(index=deduped.index, dtype="datetime64[ns, Asia/Kolkata]")
ts_ist.loc[has_z] = pd.to_datetime(deduped.loc[has_z, "created_at"], utc=True).dt.tz_convert("Asia/Kolkata")
ts_ist.loc[~has_z] = pd.to_datetime(deduped.loc[~has_z, "created_at"]).dt.tz_localize("Asia/Kolkata")

deduped["created_at_ist"] = ts_ist
deduped["hour_ist"] = deduped["created_at_ist"].dt.hour
deduped["date_ist"] = deduped["created_at_ist"].dt.date
deduped["is_night"] = (deduped["hour_ist"] >= 0) & (deduped["hour_ist"] < 4)

launch_ts = pd.Timestamp("2026-09-28 00:00:00", tz="Asia/Kolkata")
deduped["since_launch"] = deduped["created_at_ist"] >= launch_ts
week1_start = pd.Timestamp("2026-08-03 00:00:00", tz="Asia/Kolkata")
deduped["week_num"] = ((deduped["created_at_ist"] - week1_start).dt.total_seconds() // (7 * 86400)).astype("Int64") + 1

city_map = {
    "bengaluru": "Bengaluru", "bangalore": "Bengaluru", "blr": "Bengaluru",
    "mumbai": "Mumbai", "bombay": "Mumbai",
    "delhi": "Delhi", "new delhi": "Delhi", "ncr": "Delhi",
    "gurugram": "Gurugram", "gurgaon": "Gurugram",
    "hyderabad": "Hyderabad", "hyd": "Hyderabad",
}
deduped["city_clean"] = (
    deduped["city"].astype(str).str.strip().str.lower().map(city_map)
    .fillna(deduped["city"].astype(str).str.strip().str.title())
)

is_test_mask = deduped["is_test"].astype(str).str.lower().isin(["true", "1", "yes"])
non_test = deduped[~is_test_mask].copy()
delivered_all = non_test[non_test["status"].astype(str).str.upper() == "DELIVERED"].copy()
refunds_all = non_test[non_test["status"].astype(str).str.upper() == "REFUNDED"].copy()

# Margin build-up
rc_map = dict(zip(rider_costs["hour"], rider_costs["rider_cost_per_order"]))
delivered_all["rider_cost"] = delivered_all["hour_ist"].map(rc_map).astype(float)
delivered_all["packaging_cost"] = float(cost_sheet["packaging_cost_per_order"])
delivered_all["gross_profit_goods"] = float(cost_sheet["gross_margin_on_goods"]) * (delivered_all["gmv"] - delivered_all["discount"])
delivered_all["net_revenue_ex_store"] = delivered_all["gross_profit_goods"] + delivered_all["delivery_fee"]
delivered_all["on_time"] = delivered_all["delivered_minutes"] <= delivered_all["promised_minutes"]

night_store_rate = float(cost_sheet["night_store_cost_per_store_per_night_inr"])
night_enabled_stores = stores[stores["night_enabled"].astype(str).str.lower().isin(["true", "1", "yes"])].copy()
launch_dates = sorted([d for d in deduped["date_ist"].dropna().unique() if pd.Timestamp(d, tz="Asia/Kolkata") >= launch_ts])

night_deliv = delivered_all[delivered_all["since_launch"] & delivered_all["is_night"]]
store_night_counts = (
    night_deliv.groupby(["store_id", "date_ist"], dropna=False)
    .size()
    .rename("night_orders_on_store_night")
    .reset_index()
)

grid = pd.MultiIndex.from_product([night_enabled_stores["store_id"], launch_dates], names=["store_id", "date_ist"]).to_frame(index=False)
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

deliv_launch = delivered_all[delivered_all["since_launch"]]
ref_launch = refunds_all[refunds_all["created_at_ist"] >= launch_ts]
night_launch = deliv_launch[deliv_launch["is_night"]]

print("\n=== DEDUPLICATED ANSWERS (Q1 - Q12) ===")
print("Q1 - Delivered orders (all 16 weeks):", len(delivered_all))

gmv_by_city = deliv_launch.groupby("city_clean")["gmv"].sum()
ref_by_city = ref_launch.groupby("city_clean")["gmv"].sum().abs()
net_gmv = pd.DataFrame({"gross_gmv": gmv_by_city, "refund_gmv": ref_by_city}).fillna(0.0)
net_gmv["net_gmv"] = net_gmv["gross_gmv"] - net_gmv["refund_gmv"]
print("\nQ2 - Net GMV by city since launch:\n", net_gmv.sort_values("net_gmv", ascending=False).to_string())

print(f"\nQ3 - Night share since launch: {deliv_launch['is_night'].mean()*100:.4f}% ({deliv_launch['is_night'].sum()}/{len(deliv_launch)})")
print("\nQ4 - AOV (GMV) since launch:\n", deliv_launch.groupby("is_night")["gmv"].agg(["count", "mean"]))
print("\nQ5 - On-time % since launch:\n", deliv_launch.groupby("is_night")["on_time"].mean() * 100)
print("\nQ6 - Contribution margin per order since launch:\n", deliv_launch.groupby("is_night")["contribution_margin"].mean())
print("\nQ7 - Contribution margin per NIGHT order by city:\n", night_launch.groupby("city_clean")["contribution_margin"].agg(["count", "mean"]).sort_values("mean"))

cust_night_cnt = night_launch.groupby("customer_id")["order_id"].nunique()
print(f"\nQ8 - Night repeat rate: {(cust_night_cnt >= 2).mean()*100:.4f}% ({(cust_night_cnt >= 2).sum()}/{len(cust_night_cnt)})")

gmv_nd = deliv_launch.groupby("is_night")["gmv"].sum()
ref_nd = ref_launch.groupby("is_night")["gmv"].sum().abs().reindex(gmv_nd.index, fill_value=0.0)
print("\nQ9 - Refund rate (refunded GMV as % of GMV) since launch:\n", (ref_nd / gmv_nd) * 100)

print("\nQ10 - Total duplicate order rows removed:", total_dup_order_rows, f"(exact={exact_dups}, cross_system={oid_dups_after_exact})")
print("Q11 - Raw rows with timestamps in UTC:", utc_raw_count)

# Experiment metrics (M4 + Q12)
user_night = night_launch.groupby("customer_id").agg(
    night_orders=("order_id", "nunique"),
    night_gmv=("gmv", "sum"),
    night_margin=("contribution_margin", "sum"),
)
exp = exp_assign.merge(user_night, on="customer_id", how="left")
exp["night_orders"] = exp["night_orders"].fillna(0)
exp["converted"] = (exp["night_orders"] > 0).astype(int)
exp["night_gmv"] = exp["night_gmv"].fillna(0.0)
exp["night_margin"] = exp["night_margin"].fillna(0.0)

grp = exp.groupby("experiment_group")
print("\nQ12 & M4 - Experiment metrics:\n", grp[["night_orders", "converted", "night_gmv", "night_margin"]].mean().to_string())
print("Group sizes:\n", exp["experiment_group"].value_counts().to_string())

if {"free_delivery", "control"}.issubset(set(exp["experiment_group"])):
    t_ord = exp.loc[exp["experiment_group"] == "free_delivery", "night_orders"]
    c_ord = exp.loc[exp["experiment_group"] == "control", "night_orders"]
    lift_pct = (t_ord.mean() - c_ord.mean()) / c_ord.mean() * 100
    t_stat, p_val = stats.ttest_ind(t_ord, c_ord, equal_var=False)
    print(f"Night orders/user lift: {lift_pct:.4f}% | Welch t={t_stat:.4f}, p={p_val:.4e}")

    t_conv = exp.loc[exp["experiment_group"] == "free_delivery", "converted"]
    c_conv = exp.loc[exp["experiment_group"] == "control", "converted"]
    p_pool = (t_conv.sum() + c_conv.sum()) / (len(t_conv) + len(c_conv))
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / len(t_conv) + 1 / len(c_conv)))
    z_stat = (t_conv.mean() - c_conv.mean()) / se
    p_conv = 2 * (1 - stats.norm.cdf(abs(z_stat)))
    print(f"Conversion: treat={t_conv.mean()*100:.4f}%, ctrl={c_conv.mean()*100:.4f}%, z={z_stat:.4f}, p={p_conv:.4e}")
    print(f"Conversion: treat={t_conv.mean()*100:.4f}%, ctrl={c_conv.mean()*100:.4f}%, z={z_stat:.4f}, p={p_conv:.4e}")

delivered_all.to_parquet(OUT_DIR / "delivered_orders_clean.parquet", index=False)
refunds_all.to_parquet(OUT_DIR / "refunds_clean.parquet", index=False)
exp.to_parquet(OUT_DIR / "experiment_users.parquet", index=False)
grid.to_csv(OUT_DIR / "store_nights_grid.csv", index=False)