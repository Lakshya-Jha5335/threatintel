"""Unsupervised anomaly detection on bank transactions (Isolation Forest).

Run:  python detect.py
Needs: data/transactions.csv (from gen_data.py)
Outputs: data/alerts.json  v(top anomalies, ranked, NO answer-key columns)

No fraud rules and no labels are used for training. The is_fraud / pattern
columns are only read at the end to print precision and recall.
"""
import json

import pandas as pd
from sklearn.ensemble import IsolationForest

CONTAMINATION = 0.015  # expected share of anomalies (~1.5%)

df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
df = df.sort_values(["src", "timestamp"]).reset_index(drop=True)

# ---------- features (all computed from the data, no hand-set thresholds) ----------
# Velocity: how many transactions this account made in the last hour
df["tx_1h"] = (
    df.set_index("timestamp").groupby("src")["amount"].rolling("1h").count().values
)
# Amount compared with this account's usual amount
df["amount_vs_median"] = df["amount"] / df.groupby("src")["amount"].transform("median")
# Device/IP that differ from the account's usual ones
usual_dev = df.groupby("src")["device"].agg(lambda s: s.mode().iloc[0])
usual_ip = df.groupby("src")["ip"].agg(lambda s: s.mode().iloc[0])
df["new_device"] = (df["device"] != df["src"].map(usual_dev)).astype(int)
df["new_ip"] = (df["ip"] != df["src"].map(usual_ip)).astype(int)
# How many different accounts use this device (shared devices = mule rings)
df["accounts_per_device"] = df.groupby("device")["src"].transform("nunique")

FEATURES = ["amount", "amount_vs_median", "tx_1h", "new_device", "new_ip", "accounts_per_device"]

# ---------- model ----------
model = IsolationForest(n_estimators=200, contamination=CONTAMINATION, random_state=42)
df["flag"] = model.fit_predict(df[FEATURES]) == -1
df["anomaly_score"] = -model.score_samples(df[FEATURES])  # higher = more unusual

# ---------- evaluation against the hidden answer key ----------
tp = int((df["flag"] & (df["is_fraud"] == 1)).sum())
print(f"Flagged {int(df['flag'].sum())} of {len(df)} transactions")
print(f"Caught {tp}/{int(df['is_fraud'].sum())} planted fraud rows "
      f"(precision {tp / df['flag'].sum():.2f}, recall {tp / df['is_fraud'].sum():.2f})")
print("Caught by pattern:", df[df["flag"] & (df["is_fraud"] == 1)]["pattern"].value_counts().to_dict())

# ---------- save alerts (no answer-key columns) ----------
alerts = (
    df[df["flag"]]
    .sort_values("anomaly_score", ascending=False)
    .assign(alert_id=lambda d: [f"ALERT{i:04d}" for i in range(1, len(d) + 1)],
            timestamp=lambda d: d["timestamp"].astype(str))
    [["alert_id", "timestamp", "src", "dst", "amount", "device", "ip", "memo",
      "tx_1h", "amount_vs_median", "new_device", "new_ip", "accounts_per_device",
      "anomaly_score"]]
    .round(3)
)
alerts.to_json("data/alerts.json", orient="records", indent=2)
print(f"Saved {len(alerts)} alerts to data/alerts.json")