import numpy as np
import pandas as pd
from fuzzy.membership import fuzzify
from fuzzy.rules import rules

COL_MAP = {"income": "MonthlyIncome", "age": "Age", "followups": "NumberOfFollowups",
           "passport": "Passport", "product": "ProductPitched", "married": "IsMarried"}

df = pd.read_csv("Data Cleaned/Travel_val.csv")
base = df["ProdTaken"].mean()

strengths = np.zeros((len(df), len(rules)))
for i, (_, row) in enumerate(df.iterrows()):
    m = fuzzify({v: float(row[c]) for v, c in COL_MAP.items()})
    for j, (antecedents, _) in enumerate(rules):
        strengths[i, j] = min(m[var][name] for var, name in antecedents)

y = df["ProdTaken"].to_numpy()
print(f"Overall booking rate in validation: {base:.3f}\n")
print(f"{'#':<3}{'conclusion':<8}{'rule':<55}{'rows':>6}{'rate':>8}")
for j, (antecedents, out) in enumerate(rules):
    fired = strengths[:, j] >= 0.5
    text = " & ".join(f"{v}={n}" for v, n in antecedents)
    rate = y[fired].mean() if fired.sum() else float("nan")
    print(f"{j+1:<3}{out:<8}{text:<55}{fired.sum():>6}{rate:>8.3f}")