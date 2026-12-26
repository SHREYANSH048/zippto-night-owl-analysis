from pathlib import Path
import json
import pandas as pd

RAW_DIR = Path(r"D:\NEW Project\1797833337810-zippto_night_owl_v1.1")
OUT_DIR = Path(r"D:\NEW Project\zippto_night_owl\data\clean")
OUT_DIR.mkdir(parents=True, exist_ok=True)

print("=== README.md ===")
print((RAW_DIR / "README.md").read_text(encoding="utf-8"))

print("=== questions.md ===")
print((RAW_DIR / "questions.md").read_text(encoding="utf-8"))

print("=== cost_sheet.json ===")
cost_sheet = json.loads((RAW_DIR / "cost_sheet.json").read_text(encoding="utf-8"))
print(json.dumps(cost_sheet, indent=2))

files = [
    "orders.csv",
    "customers.csv",
    "experiment_assignment.csv",
    "riders.csv",
    "stores.csv",
    "cost_rider_by_hour.csv",
]
for f in files:
    df = pd.read_csv(RAW_DIR / f)
    print(f"\n--- {f}: {df.shape} ---")
    print("Columns:", list(df.columns))
    print(df.head(2).to_string())