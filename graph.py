"""Graph layer: accounts, devices and IPs as a graph, plus 4 query functions for theagent to call.  Uses NetworkX (pure Python). Every function returns plain dicts/lists so the
Uses NetworkX (pure Python). Every function returns plain dicts/lists so the
agent (and the LLM) can read the result as JSON.
"""
import json
import sys

import networkx as nx
import pandas as pd

# ---------- load data ----------
df = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
with open("data/threat_intel.json") as f:
    THREAT_INTEL = json.load(f)

# ---------- build the graph ----------
# Nodes: accounts, devices, IPs.  Edges:
#   account -[TRANSFER]-> account   (total amount, count)
#   account -[USED_DEVICE]-> device
#   account -[USED_IP]-> ip
G = nx.MultiDiGraph()

acct_to_acct = df[df["dst"].str.startswith("ACC")]
transfers = acct_to_acct.groupby(["src", "dst"])["amount"].agg(["sum", "count"]).reset_index()
for r in transfers.itertuples():
    G.add_node(r.src, kind="account")
    G.add_node(r.dst, kind="account")
    G.add_edge(r.src, r.dst, rel="TRANSFER", total=float(r.sum), count=int(r.count))

for r in df[["src", "device"]].drop_duplicates().itertuples():
    G.add_node(r.src, kind="account")
    G.add_node(r.device, kind="device")
    G.add_edge(r.src, r.device, rel="USED_DEVICE")

for r in df[["src", "ip"]].drop_duplicates().itertuples():
    G.add_node(r.ip, kind="ip")
    G.add_edge(r.src, r.ip, rel="USED_IP")


def _edges(node, rel, direction="out"):
    edges = G.out_edges(node, data=True) if direction == "out" else G.in_edges(node, data=True)
    return [(u, v, d) for u, v, d in edges if d.get("rel") == rel]


# ---------- the 4 tools ----------
def shared_devices(account: str) -> dict:
    """Devices this account used, and which OTHER accounts used the same devices."""
    out = {}
    for _, device, _ in _edges(account, "USED_DEVICE"):
        others = sorted({u for u, _, _ in _edges(device, "USED_DEVICE", "in") if u != account})
        out[device] = {"other_accounts": others[:15], "other_account_count": len(others)}
    return {"account": account, "devices": out}


def transfer_cycle(account: str, min_total: float = 100_000, max_len: int = 6) -> dict:
    """Find money cycles (A->B->...->A) through this account.

    Only transfer links with a total of at least `min_total` are followed, so
    ordinary small payments do not create noise.
    """
    H = nx.DiGraph()
    for u, v, d in G.edges(data=True):
        if d.get("rel") == "TRANSFER" and d["total"] >= min_total:
            H.add_edge(u, v, total=d["total"])
    cycles = []
    if account in H:
        for path in nx.simple_cycles(H, length_bound=max_len):
            if account in path:
                total = sum(H[a][b]["total"] for a, b in zip(path, path[1:] + path[:1]))
                cycles.append({"accounts": path, "length": len(path), "total_amount": round(total, 2)})
    cycles.sort(key=lambda c: c["total_amount"], reverse=True)
    return {"account": account, "cycles_found": len(cycles), "cycles": cycles[:5]}


def neighbors(account: str, top_k: int = 10) -> dict:
    """Strongest transfer counterparties (in and out) plus devices and IPs used."""
    sent = sorted(((v, d["total"], d["count"]) for _, v, d in _edges(account, "TRANSFER")),
                  key=lambda x: x[1], reverse=True)[:top_k]
    received = sorted(((u, d["total"], d["count"]) for u, _, d in _edges(account, "TRANSFER", "in")),
                      key=lambda x: x[1], reverse=True)[:top_k]
    fmt = lambda rows: [{"account": a, "total": round(t, 2), "count": c} for a, t, c in rows]
    return {
        "account": account,
        "sent_to": fmt(sent),
        "received_from": fmt(received),
        "devices": [v for _, v, _ in _edges(account, "USED_DEVICE")],
        "ips": [v for _, v, _ in _edges(account, "USED_IP")],
    }


def ip_reputation(ip: str) -> dict:
    """Threat-intel lookup, plus how many accounts in our data used this IP."""
    accounts = sorted({u for u, _, _ in _edges(ip, "USED_IP", "in")})
    info = THREAT_INTEL.get(ip, {"reputation": "unknown", "tags": [], "source": "none"})
    return {"ip": ip, **info, "accounts_using_ip": len(accounts), "accounts": accounts[:10]}


# ---------- demo ----------
if __name__ == "__main__":
    print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")
    acct = sys.argv[1] if len(sys.argv) > 1 else sorted(
        u for u, _, _ in _edges("DEV_RING_01", "USED_DEVICE", "in"))[0]
    print(f"\n=== Investigating {acct} ===")
    for fn, arg in [(shared_devices, acct), (transfer_cycle, acct), (neighbors, acct),
                    (ip_reputation, "185.220.101.7")]:
        print(f"\n{fn.__name__}({arg!r}):")
        print(json.dumps(fn(arg), indent=2))