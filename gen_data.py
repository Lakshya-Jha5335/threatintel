"""Synthetic bank transaction generator with planted fraud patterns. Generates a CSV file with the following columns:
- timestamp: transaction timestamp
- src: source account
- dst: destination account
- amount: transaction amount
- device: device used for the transaction
- ip: IP address used for the transaction
- memo: transaction memo
- is_fraud: flag indicating if the transaction is fraudulent
- pattern: pattern of the fraudulent transaction (if applicable)
"""
import json
import os
import random

import numpy as np
import pandas as pd

random.seed(42)
rng = np.random.default_rng(42)

N_ACCOUNTS = 500
N_NORMAL = 20_000
START = pd.Timestamp("2026-11-01")
DAYS = 30
REPORTING_LIMIT = 50_000  # structuring threshold (INR)

accounts = [f"ACC{i:04d}" for i in range(N_ACCOUNTS)]
# Each normal account has 1-2 usual devices and one usual IP
home_device = {a: [f"DEV{random.randint(0, 900):04d}"] for a in accounts}
home_ip = {a: f"10.{random.randint(0, 255)}.{random.randint(0, 255)}.{random.randint(1, 254)}" for a in accounts}
merchants = [f"MERCH{i:03d}" for i in range(80)]
memos = ["rent", "groceries", "salary", "bill payment", "emi", "shopping", "transfer", "recharge"]

rows = []


def add(ts, src, dst, amount, device, ip, memo, fraud=0, pattern="normal"):
    rows.append(dict(timestamp=ts, src=src, dst=dst, amount=round(float(amount), 2),
                     device=device, ip=ip, memo=memo, is_fraud=fraud, pattern=pattern))


# ---------- normal behaviour ----------
for _ in range(N_NORMAL):
    src = random.choice(accounts)
    dst = random.choice(merchants) if random.random() < 0.7 else random.choice(accounts)
    ts = START + pd.Timedelta(seconds=int(rng.integers(0, DAYS * 86400)))
    amount = float(np.clip(rng.lognormal(7.5, 1.0), 50, 40_000))
    add(ts, src, dst, amount, random.choice(home_device[src]), home_ip[src], random.choice(memos))

# ---------- planted fraud ----------
# 1) Structuring: many just-under-limit transfers from one account
for acc in random.sample(accounts, 4):
    base = START + pd.Timedelta(days=int(rng.integers(3, 25)))
    for k in range(12):
        add(base + pd.Timedelta(minutes=30 * k), acc, random.choice(accounts),
            REPORTING_LIMIT - rng.integers(100, 2000), home_device[acc][0], home_ip[acc],
            "transfer", 1, "structuring")

# 2) Rapid-fire burst: dozens of transfers within minutes
for acc in random.sample(accounts, 3):
    base = START + pd.Timedelta(days=int(rng.integers(3, 25)), hours=int(rng.integers(0, 24)))
    for k in range(40):
        add(base + pd.Timedelta(seconds=15 * k), acc, random.choice(accounts),
            rng.integers(2_000, 9_000), home_device[acc][0], home_ip[acc], "transfer", 1, "rapid_fire")

# 3) Mule ring: accounts share one device and pass money in a cycle
ring = random.sample(accounts, 6)
ring_device = "DEV_RING_01"
base = START + pd.Timedelta(days=15)
for lap in range(5):
    for i, acc in enumerate(ring):
        nxt = ring[(i + 1) % len(ring)]
        add(base + pd.Timedelta(hours=lap * 6 + i), acc, nxt, 90_000 - lap * 3_000 + rng.integers(-500, 500),
            ring_device, "185.220.101.7", "transfer", 1, "mule_ring")

# 4) Logins/transfers from known-bad IPs, new device, unusual amount
bad_ips = ["185.220.101.7", "45.155.205.9", "91.240.118.4"]
for acc in random.sample(accounts, 5):
    ts = START + pd.Timedelta(days=int(rng.integers(3, 25)), hours=3)
    add(ts, acc, random.choice(accounts), rng.integers(60_000, 150_000),
        f"DEV_NEW_{random.randint(0, 99):02d}", random.choice(bad_ips),
        "urgent transfer", 1, "bad_ip")

df = pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)
os.makedirs("data", exist_ok=True)
df.to_csv("data/transactions.csv", index=False)

# Fake threat-intel feed (used by the agent's ip_reputation tool)
intel = {ip: {"reputation": "malicious", "tags": ["tor-exit", "credential-stuffing"][: 1 + i % 2],
              "source": "synthetic-feed"} for i, ip in enumerate(bad_ips)}
with open("data/threat_intel.json", "w") as f:
    json.dump(intel, f, indent=2)

print(f"Wrote {len(df)} transactions, {int(df.is_fraud.sum())} fraudulent")
print(df.pattern.value_counts())