import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model as m

st.set_page_config(page_title="GPCR agonist simulation", layout="wide")

COLORS = {"S0": "#257de0", "S1": "#f47230", "S2": "#00b894", "S3": "#f2a600"}
RESP_COLOR = "#6a4ce2"
GAP = 0.1                        # minimum spacing between potencies (log10 units)
ss = st.session_state
CONFIG_SIG = m.load_config()                    # re-read config/*.csv on every run
LMIN, LMAX = np.log10(m.POTENCY_MIN), np.log10(m.POTENCY_MAX)


# ---------------------------------------------------------------- state helpers
def load_apo():
    for k, val in m.APO_PRESETS[ss.apo_preset].items():
        ss[k] = float(val)


def load_agent():
    for k, val in m.AGENT_PRESETS[ss.agent_preset].items():
        if k.startswith("p"):
            ss[k] = float(np.clip(np.log10(val), LMIN, LMAX))
        else:
            ss[k] = float(np.clip(val, 0, 100))
    order_potency("p1")                             # enforce potency 1 < 2 < 3


def order_potency(key):
    """Keep potency 1 < potency 2 < potency 3 by pushing the other sliders."""
    keys = ["p1", "p2", "p3"]
    i = keys.index(key)
    ss[key] = float(np.clip(ss[key], LMIN + i * GAP, LMAX - (2 - i) * GAP))
    for j in range(i + 1, 3):
        ss[keys[j]] = max(ss[keys[j]], ss[keys[j - 1]] + GAP)
    for j in range(i - 1, -1, -1):
        ss[keys[j]] = min(ss[keys[j]], ss[keys[j + 1]] - GAP)


# First visit, or the config tables changed: (re)load the selected presets
if ss.get("config_sig") != CONFIG_SIG:
    ss.config_sig = CONFIG_SIG
    if ss.get("apo_preset") not in m.APO_PRESETS:
        ss.apo_preset = next(iter(m.APO_PRESETS))
    if ss.get("agent_preset") not in m.AGENT_PRESETS:
        ss.agent_preset = next(iter(m.AGENT_PRESETS))
    load_apo()
    load_agent()
    c_lo, c_hi = np.log10(m.CONC_MIN), np.log10(m.CONC_MAX)
    ss.conc = float(np.clip(ss.get("conc", 1.0), c_lo, c_hi))

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    with st.container(border=True):
        st.subheader("1 · APO status")
        st.selectbox("GPCR", list(m.APO_PRESETS), key="apo_preset", on_change=load_apo)
        st.slider("S0 (% of all receptors)", 0.0, 100.0, step=1.0, key="s0")
        st.slider("S1 (% of remaining: all − S0)", 0.0, m.REMAINING_MAX, step=1.0, key="s1r")
        st.slider("S2 (% of remaining: all − S0 − S1)", 0.0, m.REMAINING_MAX, step=1.0, key="s2r")
        st.caption("S1 and S2 are limited to 99 % of the remaining receptors. S3 takes the rest.")
        st.slider("G-protein activity of S2 (% of S3)", 0.0, 100.0, step=1.0, key="a2")

        apo = m.apo_from_sliders(ss.s0, ss.s1r, ss.s2r)
        a2 = ss.a2 / 100.0
        apo_act = 100 * m.activity(apo, a2)
        st.markdown("**Computed APO state (% of total)**")
        st.dataframe(pd.DataFrame([np.round(100 * apo, 2)], columns=m.STATES), hide_index=True, width="stretch")
        st.metric("APO intrinsic activity", f"{apo_act:.2f} %", help="% of theoretical maximum (all receptors in S3)")

    with st.container(border=True):
        st.subheader("2 · Agent")
        st.selectbox("Ligand", list(m.AGENT_PRESETS), key="agent_preset", on_change=load_agent)
        for i in (1, 2, 3):
            st.slider(f"Efficacy {i} (S{i-1}⇌S{i}, %)", 0.0, 100.0, step=1.0, key=f"e{i}")
        st.caption("Potency sliders move in powers of ten. Potency 1 < 2 < 3 is enforced.")
        for i in (1, 2, 3):
            k = f"p{i}"
            st.slider(f"Potency {i} (K{i}, log10 nM)", LMIN, LMAX, step=0.05, key=k, format="%.2f",
                      on_change=order_potency, args=(k,))
            st.caption(f"= {10 ** ss[k]:.4g} nM")

show_enz = True                                # enzymatic read-out is always shown

# ---------------------------------------------------------------- compute
eff = np.array([ss.e1, ss.e2, ss.e3]) / 100.0
pot = 10 ** np.array([ss.p1, ss.p2, ss.p3])

lo, hi = np.log10(m.CONC_MIN), np.log10(m.CONC_MAX)   # 0.0001 .. 10,000 nM
x = np.logspace(lo, hi, 400)
f = m.distribution(x, apo, eff, pot)
act = 100 * m.activity(f, a2)                  # actual efficacy, % of theoretical maximum
enz = m.enzymatic(act)                         # enzymatic response, % of its own maximum

c_sel = 10 ** ss.conc
f_sel = m.distribution(c_sel, apo, eff, pot)[0]
act_sel = 100 * m.activity(f_sel, a2)

# ---------------------------------------------------------------- layout
st.title("GPCR agonist simulation")
st.caption("Thermodynamic equilibrium model: how an agonist redistributes the receptor over states S0–S3. "
           "Agonist is in large excess over receptor. Concentrations in nM.")

st.slider("Agonist concentration (log10 nM)", float(np.log10(m.CONC_MIN)), float(np.log10(m.CONC_MAX)),
          step=0.05, key="conc", format="%.2f")

col1, col2 = st.columns([2, 1])
with col1:
    st.markdown(f"**State distribution at [A] = {c_sel:.3g} nM**")
    bar = go.Figure()
    bar.add_trace(go.Bar(x=m.STATES, y=100 * apo, name="APO (no agonist)", marker_color="#c4c4c4",
                         hovertemplate="%{x}: %{y:.2f} %<extra>APO</extra>"))
    bar.add_trace(go.Bar(x=m.STATES, y=100 * f_sel, name="With agonist (state colours)",
                         marker_color=[COLORS[s] for s in m.STATES],
                         hovertemplate="%{x}: %{y:.2f} %<extra>with agonist</extra>"))
    bar.update_layout(barmode="group", bargap=0.3, bargroupgap=0.08, height=320, plot_bgcolor="white",
                      margin=dict(l=10, r=10, t=30, b=10), legend=dict(orientation="h", x=0.5, xanchor="center", y=-0.15, yanchor="top"),
                      yaxis=dict(title="% of receptors", range=[0, 105], gridcolor="#eee"))
    st.plotly_chart(bar, width="stretch")
with col2:
    st.metric("Actual efficacy at this concentration", f"{act_sel:.2f} %",
              delta=f"{act_sel - apo_act:+.2f} % vs APO")
    st.caption("% of theoretical maximum (all receptors in S3)")
    if show_enz:
        st.metric("Enzymatic response at this concentration", f"{float(m.enzymatic(act_sel)):.1f} %")
    e_act = m.ec50(x, act)
    st.metric("EC50, actual efficacy", f"{e_act:.3g} nM" if e_act else "– (none or biphasic)")
    if show_enz:
        e_enz = m.ec50(x, enz)
        st.metric("EC50, enzymatic response", f"{e_enz:.3g} nM" if e_enz else "–")
        if apo_act >= m.ENZYME_SATURATION:
            st.caption(f"APO intrinsic activity is already ≥ {m.ENZYME_SATURATION:g} %, "
                       "so the enzymatic read-out is saturated even without agonist.")

# Two stacked charts with identical x-axes. Fixed margins keep the plot areas aligned.
MARGIN = dict(l=80, r=80, t=40, b=10)
XAX = dict(type="log", range=[lo, hi], exponentformat="power", showgrid=True, gridcolor="#eee",
           title="Agonist concentration (nM)", dtick=1)
LEGEND_BELOW = dict(orientation="h", x=0.5, xanchor="center", y=-0.25, yanchor="top")
vline = dict(x=c_sel, line=dict(color="#666", dash="dot", width=1))

st.markdown("**State distribution vs agonist concentration**")
fig1 = go.Figure()
for i, s in enumerate(m.STATES):
    fig1.add_trace(go.Scatter(x=x, y=100 * f[:, i], mode="lines", name=s, line=dict(color=COLORS[s], width=2),
                              hovertemplate=f"{s}: %{{y:.2f}} %<extra></extra>"))
fig1.add_vline(**vline)
fig1.update_layout(height=400, plot_bgcolor="white", hovermode="x unified", margin=MARGIN,
                   xaxis=XAX, yaxis=dict(title="% of receptors", range=[-2, 102], gridcolor="#eee", automargin=False),
                   legend=LEGEND_BELOW)
st.plotly_chart(fig1, width="stretch")

st.markdown("**Concentration–response**")
fig2 = go.Figure()
contrib_s2 = 100 * f[:, 2] * a2                 # response from receptors in S2
contrib_s3 = 100 * f[:, 3]                      # response from receptors in S3


def _rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)}, {int(h[2:4], 16)}, {int(h[4:6], 16)}, {alpha})"


fig2.add_trace(go.Scatter(x=x, y=contrib_s2, mode="lines", name="Contribution of S2", stackgroup="resp",
                          line=dict(color=COLORS["S2"], width=1), fillcolor=_rgba(COLORS["S2"], 0.35),
                          hovertemplate="S2: %{y:.2f} %<extra></extra>"))
fig2.add_trace(go.Scatter(x=x, y=contrib_s3, mode="lines", name="Contribution of S3", stackgroup="resp",
                          line=dict(color=COLORS["S3"], width=1), fillcolor=_rgba(COLORS["S3"], 0.35),
                          hovertemplate="S3: %{y:.2f} %<extra></extra>"))
fig2.add_trace(go.Scatter(x=x, y=act, mode="lines", name="Total response",
                          line=dict(color="#000000", width=2.5),
                          hovertemplate="total: %{y:.2f} %<extra></extra>"))
fig2.add_vline(**vline)
fig2.update_layout(height=420, plot_bgcolor="white", hovermode="x unified", margin=MARGIN, xaxis=XAX,
                   yaxis=dict(title="Response (% of theoretical maximum)", range=[-2, 102], gridcolor="#eee",
                              automargin=False),
                   legend={**LEGEND_BELOW, "traceorder": "normal"})
st.plotly_chart(fig2, width="stretch")

with st.expander("Data table"):
    xs = np.logspace(lo, hi, 41)
    fs = m.distribution(xs, apo, eff, pot)
    df = pd.DataFrame(100 * fs, columns=[f"{s} (%)" for s in m.STATES])
    df.insert(0, "Agonist concentration (nM)", xs)
    df["Actual efficacy (% of theor. max)"] = 100 * m.activity(fs, a2)
    df["Enzymatic response (%)"] = m.enzymatic(df["Actual efficacy (% of theor. max)"])
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "gpcr_simulation.csv", "text/csv")

REPO = "https://github.com/Illum-Biotech/gpcr-simulation/blob/main/config/"
with st.expander("Settings and presets (editable tables)"):
    st.markdown("These tables live in the `config/` folder of the GitHub repo. Edit them there "
                "(pencil icon → change → *Commit changes*); the app updates within a minute or two.")
    for fname, title in [("settings.csv", "Axes and slider ranges"), ("gpcrs.csv", "GPCRs"),
                         ("ligands.csv", "Ligands")]:
        st.markdown(f"**{title}** · [edit `{fname}` on GitHub]({REPO}{fname})")
        st.dataframe(pd.read_csv(m.CONFIG / fname), hide_index=True, width="stretch")

with st.expander("Model and assumptions"):
    st.markdown(m.__doc__)
