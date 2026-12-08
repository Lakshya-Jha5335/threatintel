"""Bank Threat Intelligence Console (Streamlit).

Run:  streamlit run app.py
Needs: data/alerts.json (detect.py or detect_lite.py), graph.py, agent_lg.py,
       and Ollama running if you want AI-written reports.
"""
import json
import urllib.request
from datetime import datetime

import networkx as nx
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from langgraph.graph import END, START, StateGraph

import agent_lg as ag
import graph as kg

st.set_page_config(page_title="Bank Threat Intel Console", page_icon="🛡️", layout="wide")

LEVEL_COLOR = {"CRITICAL": "#FF4D6A", "HIGH": "#FF9F43", "MEDIUM": "#F7D154", "LOW": "#3DDC97"}
LEVEL_ICON = {"CRITICAL": "🔴", "HIGH": "🟠", "MEDIUM": "🟡", "LOW": "🟢"}
CASES_PATH = "data/cases.json"
PLOT_CFG = {"displayModeBar": False}

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; max-width: 1400px;}
.hero {background: linear-gradient(120deg, #16224a 0%, #1b2f6b 45%, #3b2a7a 100%);
       border: 1px solid #2c3a6e; border-radius: 16px; padding: 22px 28px; margin-bottom: 18px;}
.hero h1 {margin: 0; font-size: 1.9rem; letter-spacing: .2px;}
.hero p {margin: 4px 0 0 0; color: #b8c3e6; font-size: .98rem;}
.kpi {background: #131B31; border: 1px solid #243055; border-radius: 14px; padding: 16px 18px;}
.kpi .label {color: #8b97bd; font-size: .78rem; text-transform: uppercase; letter-spacing: .08em;}
.kpi .value {font-size: 2rem; font-weight: 700; line-height: 1.15; margin-top: 2px;}
.kpi .sub {color: #8b97bd; font-size: .8rem; margin-top: 2px;}
.badge {display: inline-block; padding: 3px 12px; border-radius: 999px; font-weight: 700; font-size: .8rem; color: #0B1020;}
.card {background: #131B31; border: 1px solid #243055; border-radius: 14px; padding: 16px 20px; margin-bottom: 12px;}
.card h4 {margin: 0 0 8px 0; font-size: .85rem; color: #8b97bd; text-transform: uppercase; letter-spacing: .08em;}
.flag {background: #1a2442; border-left: 3px solid #5B8CFF; border-radius: 6px; padding: 7px 12px; margin: 6px 0; font-size: .92rem;}
.small {color: #8b97bd; font-size: .82rem;}
div[data-testid="stTabs"] button {font-size: 1rem;}
</style>
""", unsafe_allow_html=True)


# ------------------------------------------------------------------ data helpers
def ollama_status():
    try:
        with urllib.request.urlopen(ag.OLLAMA_URL + "/api/tags", timeout=1.5) as r:
            return True, [m["name"] for m in json.loads(r.read()).get("models", [])]
    except Exception:
        return False, []


@st.cache_data
def load_alerts():
    with open("data/alerts.json") as f:
        return json.load(f)


def signal_names(flags):
    names = []
    for f in flags:
        if f.startswith("Device shared"):
            names.append("Shared device")
        elif f.startswith("Money cycle"):
            names.append("Money cycle")
        elif f.startswith("IP "):
            names.append("Malicious IP")
        elif "within one hour" in f:
            names.append("Burst activity")
        elif "usual amount" in f:
            names.append("Unusual amount")
    return names


@st.cache_data(show_spinner="Checking every alert against the graph...")
def score_all():
    rows = []
    for a in load_alerts():
        s = {"alert": a}
        s.update(ag.enrich(s))
        s.update(ag.score(s))
        rows.append({"alert_id": a["alert_id"], "risk_score": s["risk_score"],
                     "risk_level": s["risk_level"], "signals": signal_names(s["flags"])})
    return pd.DataFrame(rows)


@st.cache_data
def evidence_for(alert_id):
    a = next(x for x in load_alerts() if x["alert_id"] == alert_id)
    s = {"alert": a}
    s.update(ag.enrich(s))
    s.update(ag.score(s))
    return s


def load_cases():
    try:
        with open(CASES_PATH) as f:
            return json.load(f)
    except (FileNotFoundError, ValueError):
        return []


def upsert_case(state, decision):
    cases = [c for c in load_cases() if c["alert_id"] != state["alert"]["alert_id"]]
    cases.append({
        "alert_id": state["alert"]["alert_id"], "account": state["alert"]["src"],
        "risk_score": state["risk_score"], "risk_level": state["risk_level"],
        "flags": state["flags"], "report": state["report"], "llm_used": state["llm_used"],
        "decision": decision, "reviewed_at": datetime.now().isoformat(timespec="seconds"),
    })
    with open(CASES_PATH, "w") as f:
        json.dump(cases, f, indent=2)


def decisions_by_alert():
    return {c["alert_id"]: c["decision"] for c in load_cases()}


# ------------------------------------------------------------------ LangGraph pipeline
def template_report(state):
    a = state["alert"]
    return {
        "summary": (f"Transaction {a['alert_id']} from {a['src']} scored {state['risk_score']}/100 "
                    f"({state['risk_level']}) on the evidence checks."),
        "reasons": state["flags"] or ["Statistically unusual compared with normal activity"],
        "recommended_action": ("Escalate to the fraud team and freeze outgoing transfers pending review."
                               if state["risk_score"] >= 50 else "Monitor the account."),
    }


@st.cache_resource
def get_pipeline(use_llm: bool):
    def explain_node(state):
        if use_llm:
            return ag.explain(state)  # LLM report, with template fallback inside
        return {"llm_used": False, "report": template_report(state)}

    g = StateGraph(ag.CaseState)
    g.add_node("enrich", ag.enrich)
    g.add_node("score", ag.score)
    g.add_node("explain", explain_node)
    g.add_edge(START, "enrich")
    g.add_edge("enrich", "score")
    g.add_edge("score", "explain")
    g.add_edge("explain", END)
    return g.compile()


# ------------------------------------------------------------------ charts
def gauge(score, level):
    fig = go.Figure(go.Indicator(
        mode="gauge+number", value=score, number={"font": {"size": 44, "color": LEVEL_COLOR[level]}},
        gauge={"axis": {"range": [0, 100], "tickcolor": "#8b97bd"}, "bar": {"color": LEVEL_COLOR[level], "thickness": .28},
               "bgcolor": "#1a2442", "borderwidth": 0,
               "steps": [{"range": [0, 25], "color": "#17302b"}, {"range": [25, 50], "color": "#33301a"},
                         {"range": [50, 75], "color": "#35261a"}, {"range": [75, 100], "color": "#3a1b27"}]}))
    fig.update_layout(height=215, margin=dict(l=20, r=20, t=10, b=20), paper_bgcolor="rgba(0,0,0,0)",
                      font={"color": "#E6EAF2"})
    return fig


def level_donut(df):
    order = ["CRITICAL", "HIGH", "MEDIUM", "LOW"]
    counts = [int((df.risk_level == l).sum()) for l in order]
    fig = go.Figure(go.Pie(labels=order, values=counts, hole=.62, sort=False,
                           marker=dict(colors=[LEVEL_COLOR[l] for l in order], line=dict(color="#0B1020", width=2)),
                           textinfo="value", textfont=dict(size=14)))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      title=dict(text="Alerts by risk level", font=dict(size=14, color="#8b97bd")),
                      legend=dict(font=dict(color="#E6EAF2")), font={"color": "#E6EAF2"})
    return fig


def signal_bars(df):
    counts = pd.Series([s for sig in df.signals for s in sig]).value_counts().sort_values()
    fig = go.Figure(go.Bar(x=counts.values, y=counts.index, orientation="h", marker_color="#5B8CFF",
                           text=counts.values, textposition="outside"))
    fig.update_layout(height=260, margin=dict(l=10, r=30, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", title=dict(text="Evidence signals found", font=dict(size=14, color="#8b97bd")),
                      xaxis=dict(showgrid=False, visible=False, range=[0, counts.max() * 1.22]), yaxis=dict(tickfont=dict(size=13)),
                      font={"color": "#E6EAF2"})
    return fig


def neighborhood_figure(alert, ev):
    G, account = kg.G, alert["src"]
    nodes = {account, alert["ip"]}
    for r in ev["neighbors"]["sent_to"][:4] + ev["neighbors"]["received_from"][:4]:
        nodes.add(r["account"])
    for c in ev["cycles"]["cycles"][:1]:
        nodes.update(c["accounts"])
    for dev, info in ev["shared_devices"]["devices"].items():
        nodes.add(dev)
        nodes.update(info["other_accounts"][:6])
    nodes.update(ev["neighbors"]["ips"][:3])

    transfers, links = [], []
    for u in nodes:
        for v in G.successors(u):
            if v not in nodes:
                continue
            for _, d in G.get_edge_data(u, v).items():
                if d["rel"] == "TRANSFER" and (d["total"] >= 20000 or account in (u, v)):
                    transfers.append((u, v, d["total"]))
                elif d["rel"] in ("USED_DEVICE", "USED_IP"):
                    links.append((u, v))
    U = nx.Graph()
    U.add_nodes_from(nodes)
    U.add_edges_from([(u, v) for u, v, _ in transfers] + links)
    U.remove_nodes_from(list(nx.isolates(U)))
    nodes = set(U.nodes)
    pos = nx.spring_layout(U, seed=11, k=1.4 / max(len(nodes), 1) ** .5, iterations=250)

    fig = go.Figure()
    lx, ly = [], []
    for u, v in links:
        lx += [pos[u][0], pos[v][0], None]
        ly += [pos[u][1], pos[v][1], None]
    fig.add_trace(go.Scatter(x=lx, y=ly, mode="lines", line=dict(color="#3a4670", width=1, dash="dot"),
                             hoverinfo="skip", showlegend=False))
    max_t = max([t for _, _, t in transfers] or [1])
    for u, v, t in transfers:
        (x0, y0), (x1, y1) = pos[u], pos[v]
        fig.add_annotation(x=x0 + .84 * (x1 - x0), y=y0 + .84 * (y1 - y0), ax=x0 + .14 * (x1 - x0), ay=y0 + .14 * (y1 - y0),
                           xref="x", yref="y", axref="x", ayref="y", showarrow=True, arrowhead=3, arrowsize=1.1,
                           arrowwidth=1 + 3 * t / max_t, arrowcolor="#FF6B81" if t > 100000 else "#5B8CFF", opacity=.85)

    def kind(n):
        return G.nodes[n].get("kind", "account")

    groups = {
        "This account": [n for n in nodes if n == account],
        "Other accounts": [n for n in nodes if kind(n) == "account" and n != account],
        "Devices": [n for n in nodes if kind(n) == "device"],
        "Bad IP": [n for n in nodes if kind(n) == "ip" and kg.THREAT_INTEL.get(n, {}).get("reputation") == "malicious"],
        "Other IP": [n for n in nodes if kind(n) == "ip" and kg.THREAT_INTEL.get(n, {}).get("reputation") != "malicious"],
    }
    style = {"This account": ("#FF4D6A", "circle", 26), "Other accounts": ("#5B8CFF", "circle", 17),
             "Devices": ("#FF9F43", "diamond", 18), "Bad IP": ("#B14DFF", "square", 18), "Other IP": ("#6b7699", "square", 13)}
    for name, members in groups.items():
        if not members:
            continue
        color, symbol, size = style[name]
        fig.add_trace(go.Scatter(
            x=[pos[n][0] for n in members], y=[pos[n][1] for n in members], mode="markers+text", name=name,
            text=[n.replace("DEV_RING_01", "RING DEVICE") for n in members], textposition="bottom center",
            textfont=dict(size=10, color="#cfd6ee"), hovertext=members, hoverinfo="text",
            marker=dict(color=color, symbol=symbol, size=size, line=dict(color="#0B1020", width=2))))
    fig.update_layout(height=470, margin=dict(l=0, r=0, t=10, b=0), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", xaxis=dict(visible=False), yaxis=dict(visible=False),
                      legend=dict(orientation="h", y=1.04, font=dict(color="#E6EAF2")), hovermode="closest")
    return fig


def badge(level):
    return f"<span class='badge' style='background:{LEVEL_COLOR[level]}'>{level}</span>"


# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.markdown("### 🛡️ Threat Intel Console")
    st.caption("Anomaly detection, graph analysis and an AI analyst assistant")
    up, models = ollama_status()
    use_llm = st.toggle("AI-written reports (Ollama)", value=up, help="Off = instant template reports, no LLM call")
    if up:
        st.success("Ollama connected", icon="✅")
        default_idx = models.index(ag.MODEL) if ag.MODEL in models else 0
        chosen = st.selectbox("Model", models, index=default_idx) if models else ag.MODEL
        try:
            ag.llm.model = chosen
            ag.MODEL = chosen
        except Exception:
            pass
    else:
        st.warning("Ollama not reachable. Reports use the template fallback.", icon="⚠️")
        use_llm = False
    st.divider()
    st.caption("Data is **synthetic**. The model flags unusual behavior without fraud rules or labels; "
               "the risk score is computed from evidence in code; the LLM only explains; a human decides.")

# ------------------------------------------------------------------ page
alerts = load_alerts()
scores = score_all()
alerts_df = pd.DataFrame(alerts).merge(scores, on="alert_id")
decided = decisions_by_alert()
alerts_df["status"] = alerts_df["alert_id"].map(lambda i: decided.get(i, "new"))
alerts_df = alerts_df.sort_values(["risk_score", "anomaly_score"], ascending=False).reset_index(drop=True)

st.markdown("""
<div class="hero"><h1>🛡️ Bank Threat Intelligence Console</h1>
<p>Unsupervised anomaly detection &rarr; graph evidence &rarr; deterministic risk score &rarr; AI analyst report &rarr; human decision</p></div>
""", unsafe_allow_html=True)

tab_triage, tab_cases, tab_how = st.tabs(["🚨 Triage console", "🗂️ Case log", "🧭 How it works"])

# ============================== TRIAGE ==============================
with tab_triage:
    n_tx = len(kg.df)
    n_alerts = len(alerts_df)
    n_hi = int(alerts_df.risk_level.isin(["CRITICAL", "HIGH"]).sum())
    n_done = int((alerts_df.status != "new").sum())
    k1, k2, k3, k4 = st.columns(4)
    for col, label, value, sub, color in [
        (k1, "Transactions scanned", f"{n_tx:,}", "last 30 days (synthetic)", "#E6EAF2"),
        (k2, "Alerts flagged", f"{n_alerts}", f"{n_alerts / n_tx:.1%} of all transactions", "#5B8CFF"),
        (k3, "Critical + High", f"{n_hi}", "need analyst attention", "#FF4D6A"),
        (k4, "Cases decided", f"{n_done}", f"{n_alerts - n_done} still open", "#3DDC97")]:
        col.markdown(f"<div class='kpi'><div class='label'>{label}</div>"
                     f"<div class='value' style='color:{color}'>{value}</div><div class='sub'>{sub}</div></div>",
                     unsafe_allow_html=True)

    c1, c2 = st.columns(2)
    c1.plotly_chart(level_donut(alerts_df), width="stretch", config=PLOT_CFG)
    c2.plotly_chart(signal_bars(alerts_df), width="stretch", config=PLOT_CFG)

    st.markdown("#### Alert queue")
    f1, f2, f3 = st.columns([2, 2, 1])
    levels = f1.multiselect("Risk level", ["CRITICAL", "HIGH", "MEDIUM", "LOW"], default=["CRITICAL", "HIGH", "MEDIUM", "LOW"])
    query = f2.text_input("Search account, device or IP", placeholder="e.g. ACC0298 or DEV_RING_01")
    only_open = f3.checkbox("Open only", value=False)
    view = alerts_df[alerts_df.risk_level.isin(levels)]
    if query:
        q = query.strip().lower()
        view = view[view.apply(lambda r: q in f"{r.src} {r.dst} {r.device} {r.ip}".lower(), axis=1)]
    if only_open:
        view = view[view.status == "new"]
    view = view.reset_index(drop=True)

    table = pd.DataFrame({
        "Alert": view.alert_id,
        "Level": view.risk_level.map(lambda l: f"{LEVEL_ICON[l]} {l}"),
        "Risk": view.risk_score,
        "Account": view.src,
        "To": view.dst,
        "Amount (INR)": view.amount,
        "Device": view.device,
        "IP": view.ip,
        "Time": view.timestamp,
        "Status": view.status.str.replace("_", " "),
    })
    event = st.dataframe(
        table, hide_index=True, height=300, on_select="rerun", selection_mode="single-row", key="queue",
        column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d"),
                       "Amount (INR)": st.column_config.NumberColumn(format="%,.0f")})

    if view.empty:
        st.info("No alerts match the filters.")
        st.stop()
    rows = event.selection.rows if event and event.selection else []
    row = view.iloc[rows[0]] if rows else view.iloc[0]
    if not rows:
        st.caption("Showing the highest-risk alert in the list. Click any row to investigate a different one.")

    alert = next(a for a in alerts if a["alert_id"] == row.alert_id)
    ev = evidence_for(alert["alert_id"])
    level, risk = ev["risk_level"], ev["risk_score"]

    st.markdown("---")
    h1, h2 = st.columns([3, 1])
    h1.markdown(f"### Investigation: {alert['alert_id']} &nbsp; {badge(level)}", unsafe_allow_html=True)
    h1.markdown(f"<span class='small'>{alert['src']} &rarr; {alert['dst']} &nbsp;|&nbsp; INR {alert['amount']:,.2f} "
                f"&nbsp;|&nbsp; {alert['timestamp']} &nbsp;|&nbsp; memo: <i>{str(alert['memo'])[:40]}</i></span>",
                unsafe_allow_html=True)
    run = h2.button("🔍 Run AI investigation", type="primary", width="stretch")

    if "results" not in st.session_state:
        st.session_state.results = {}
    if run:
        with st.spinner("Agent is investigating (graph lookups, scoring, writing the report)..."):
            st.session_state.results[alert["alert_id"]] = get_pipeline(use_llm).invoke({"alert": alert})
    result = st.session_state.results.get(alert["alert_id"])

    left, right = st.columns([5, 6])
    with left:
        st.plotly_chart(gauge(risk, level), width="stretch", config=PLOT_CFG)
        flags_html = "".join(f"<div class='flag'>{f}</div>" for f in ev["flags"]) or "<div class='small'>No strong evidence signals.</div>"
        st.markdown(f"<div class='card'><h4>Evidence found by the graph checks</h4>{flags_html}</div>", unsafe_allow_html=True)

        if result:
            r = result["report"]
            who = f"LLM {ag.MODEL}" if result["llm_used"] else "template"
            reasons = "".join(f"<div class='flag'>{x}</div>" for x in r["reasons"])
            st.markdown(f"<div class='card'><h4>Analyst report &middot; written by {who}</h4>"
                        f"<p>{r['summary']}</p>{reasons}"
                        f"<p style='margin-top:10px'><b>Recommended action:</b> {r['recommended_action']}</p></div>",
                        unsafe_allow_html=True)
            st.caption("Human review required. Nothing is escalated automatically.")
            b1, b2, b3 = st.columns(3)
            if b1.button("🚨 Escalate", width="stretch", key=f"esc_{alert['alert_id']}"):
                upsert_case({**result}, "escalated"); st.toast("Case escalated to the fraud team", icon="🚨"); st.rerun()
            if b2.button("✅ Dismiss", width="stretch", key=f"dis_{alert['alert_id']}"):
                upsert_case({**result}, "dismissed"); st.toast("Case dismissed", icon="✅"); st.rerun()
            if b3.button("⏸️ Keep open", width="stretch", key=f"pen_{alert['alert_id']}"):
                upsert_case({**result}, "pending_review"); st.toast("Saved as pending", icon="⏸️"); st.rerun()
        else:
            st.info("Click **Run AI investigation** to generate the analyst report and take a decision.")
        if row.status != "new":
            st.markdown(f"Current status: **{row.status.replace('_', ' ')}**")

    with right:
        st.markdown("<div class='card'><h4>Connection map &middot; who is linked to this account</h4>"
                    "<span class='small'>Red arrows = large transfers. Orange diamonds = devices, purple squares = known-bad IPs.</span></div>",
                    unsafe_allow_html=True)
        st.plotly_chart(neighborhood_figure(alert, ev["evidence"]), width="stretch", config=PLOT_CFG)

    with st.expander("Raw evidence (what the graph tools returned)"):
        st.json(ev["evidence"], expanded=False)

# ============================== CASE LOG ==============================
with tab_cases:
    cases = load_cases()
    st.markdown("#### Decisions made by analysts")
    if not cases:
        st.info("No cases yet. Run an investigation and choose Escalate, Dismiss or Keep open.")
    else:
        cdf = pd.DataFrame([{
            "Alert": c["alert_id"], "Account": c["account"], "Risk": c["risk_score"], "Level": c["risk_level"],
            "Decision": c["decision"].replace("_", " "), "Report by": "LLM" if c["llm_used"] else "template",
            "Reviewed": c["reviewed_at"], "Summary": c["report"]["summary"]} for c in cases])
        st.dataframe(cdf.sort_values("Reviewed", ascending=False), hide_index=True,
                     column_config={"Risk": st.column_config.ProgressColumn("Risk", min_value=0, max_value=100, format="%d")})
        st.download_button("⬇️ Export case log (CSV)", cdf.to_csv(index=False), "case_log.csv", "text/csv")

# ============================== HOW IT WORKS ==============================
with tab_how:
    st.markdown("#### The pipeline")
    st.graphviz_chart("""
    digraph G { rankdir=LR; bgcolor="transparent";
      node [shape=box, style="rounded,filled", fillcolor="#1b2547", color="#5B8CFF", fontcolor="#E6EAF2", fontname="Helvetica", margin="0.2,0.12"];
      edge [color="#8b97bd"];
      tx [label="Transactions\\n(20k, synthetic)"]; det [label="Anomaly detector\\n(unsupervised)"];
      enrich [label="enrich\\ngraph lookups"]; score [label="score\\nrisk in code"]; explain [label="explain\\nLLM report"];
      human [label="Human review", fillcolor="#3a2a6e"]; log [label="Case log"];
      tx -> det -> enrich -> score -> explain -> human -> log; }
    """)
    a, b = st.columns(2)
    with a:
        st.markdown("""
**Stages**
1. **Detect:** an unsupervised model flags unusual transactions. No fraud rules, no labels.
2. **Enrich:** four graph tools check shared devices, money cycles, counterparties and IP reputation.
3. **Score:** a 0-100 risk score from fixed evidence checks. Auditable, not an AI guess.
4. **Explain:** a local LLM (Ollama) writes the analyst report from the evidence.
5. **Decide:** a person escalates or dismisses. Every decision is logged.
""")
    with b:
        st.markdown("""
**Design choices for a bank**
- The LLM runs **locally**, so no customer data leaves the machine.
- The LLM is **read-only**: it explains and never acts.
- Alert text (such as memos) is treated as **untrusted**, to resist prompt injection.
- If the LLM is unavailable, a **template report** keeps the pipeline running.
- LangGraph defines the investigation as nodes and edges, so steps are easy to test, add or reorder.
""")
    st.caption("All data in this demo is synthetic. Planted patterns: structuring, rapid-fire bursts, a mule ring, known-bad IPs.")