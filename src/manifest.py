import pandas as pd
m = pd.read_csv("audit_out/manifest.csv")
print(m.groupby(["height", "width"]).size())
print(m.groupby("tumor_type")["mask_area_pct"].describe())
print(m.groupby("patient_id").size().describe())