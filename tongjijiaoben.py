import pandas as pd, os
base = "data/sample"
splits = ["train","dev","test"]
rows = {}
for s in splits:
    p = os.path.join(base, f"{s}.csv")
    df = pd.read_csv(p)
    rows[s] = len(df)
total = sum(rows.values())
print("Split,Rows,Share")
for s in splits:
    share = rows[s] / total * 100 if total else 0
    print(f"{s},{rows[s]},{share:.2f}%")
print(f"total,{total},100.00%")