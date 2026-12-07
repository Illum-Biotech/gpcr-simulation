import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import model as m

st.set_page_config(page_title="GPCR agonist simulation", layout="wide")

COLORS = {"S0": "#257de0", "S1": "#f47230", "S2": "#00b894", "S3": "#f2a600"}
ACT_COLOR = "#6a4ce2"
GAP = 0.1                        # minimum spacing between potencies (log10 units)
LMIN, LMAX = np.log10(m.POTENCY_MIN), np.log10(m.POTENCY_MAX)


# ---------------------------------------------------------------- state helpers
def load_preset():
    v = dict(m.DEFAULTS)
    v.update(m.PRESETS[st.session_state.preset])
    for k, val in v.items():
        st.session_state[k] = float(np.log10(val)) if k.startswith("p") else float(val)
    sync_s0()


def sync_s0():
    st.session_state.s0 = 100.0 - st.session_state.s1 - st.session_state.s2 - st.session_state.s3


def clamp_state(key):
    """Keep S1+S2+S3 <= 100 by limiting the slider that was just moved."""
    others = sum(st.session_state[k] for k in ("s1", "s2", "s3") if k != key)
    st.session_state[key] = min(st.session_state[key], 100.0 - others)
    sync_s0()


def order_potency(key):
    """Keep potency 1 < potency 2 < potency 3 by pushing the other sliders."""
    keys = ["p1", "p2", "p3"]
    i = keys.index(key)
    st.session_state[key] = float(np.clip(st.session_state[key], LMIN + i * GAP, LMAX - (2 - i) * GAP))
    for j in range(i + 1, 3):
        st.session_state[keys[j]] = max(st.session_state[keys[j]], st.session_state[keys[j - 1]] + GAP)
    for j in range(i - 1, -1, -1):
        st.session_state[keys[j]] = min(st.session_state[keys[j]], st.session_state[keys[j + 1]] - GAP)


if "preset" not in st.session_state:
    st.session_state.preset = next(iter(m.PRESETS))
    load_preset()
    st.session_state.conc = 1.0

# ---------------------------------------------------------------- sidebar
with st.sidebar:
    st.selectbox("Preset", list(m.PRESETS), key="preset", on_change=load_preset)
    st.button("Reset to preset", on_click=load_preset)

    with st.container(border=True):
        st.subheader("1 · APO status")
        st.caption("State distribution without agonist. S0 takes whatever is left, so the total is always 100 %.")
        st.slider("S0 (%)", 0.0, 100.0, key="s0", disabled=True)
        for k in ("s1", "s2", "s3"):
            st.slider(f"{k.upper()} (%)", 0.0, 100.0, step=1.0, key=k, on_change=clamp_state, args=(k,))
        st.markdown("**State activity**")
        st.caption("S0 = 0 %, S1 = 0 %, S3 = 100 % (fixed)")
        st.slider("S2 activity (%)", 0.0, 100.0, step=1.0, key="a2")

    with st.container(border=True):
        st.subheader("2 · Agent")
        for i in (1, 2, 3):
            st.slider(f"Efficacy {i} (S{i-1}⇌S{i}, %)", 0.0, 100.0, step=1.0, key=f"e{i}")
        st.caption("Potency sliders move in powers of ten. Potency 1 < 2 < 3 is enforced.")
        for i in (1, 2, 3):
            k = f"p{i}"
            st.slider(f"Potency {i} (K{i}, log10 nM)", LMIN, LMAX, step=0.05, key=k, format="%.2f",
                      on_change=order_potency, args=(k,))
            st.caption(f"= {10 ** st.session_state[k]:.4g} nM")

    with st.container(border=True):
        st.subheader("Measurement")
        noise = st.slider("Noise on activity points (% SD)", 0.0, 10.0, 0.0, 0.5)
        seed = st.number_input("Random seed", 0, value=0, step=1)

# ---------------------------------------------------------------- compute
ss = st.session_state
apo = np.array([ss.s0, ss.s1, ss.s2, ss.s3]) / 100.0
eff = np.array([ss.e1, ss.e2, ss.e3]) / 100.0
pot = 10 ** np.array([ss.p1, ss.p2, ss.p3])
a2 = ss.a2 / 100.0

lo, hi = m.auto_range(apo, eff, pot)
x_line = np.logspace(lo, hi, 400)
f_line = m.distribution(x_line, apo, eff, pot)
x_pts = np.logspace(lo, hi, 21)          # simulated dilution series across the range
act_pts = 100 * m.activity(m.distribution(x_pts, apo, eff, pot), a2)
act_pts = act_pts + np.random.default_rng(int(seed)).normal(0, noise, x_pts.size)
fit = m.fit_hill(x_pts, act_pts)

# ---------------------------------------------------------------- layout
st.title("GPCR agonist simulation")
st.caption("Thermodynamic equilibrium model: how an agonist redistributes the receptor over states S0–S3. Agonist is in large excess over receptor.")

LOGX = dict(type="log", range=[lo, hi], title="Agonist concentration (nM)", exponentformat="power", showgrid=True, gridcolor="#eee")
BASE = dict(margin=dict(l=10, r=10, t=40, b=10), plot_bgcolor="white", hovermode="x unified",
            legend=dict(orientation="h", y=1.12))

st.slider("Agonist concentration (log10 nM)", float(np.log10(m.CONC_MIN)), float(np.log10(m.CONC_MAX)),
          step=0.05, key="conc", format="%.2f")
c_sel = 10 ** ss.conc
f_sel = m.distribution(c_sel, apo, eff, pot)[0]

col1, col2 = st.columns([1, 2])
with col1:
    st.markdown(f"**State distribution at [A] = {c_sel:.3g} nM**")
    bar = go.Figure()
    bar.add_trace(go.Bar(x=m.STATES, y=100 * apo, name="APO (no agonist)", marker_color="#c4c4c4",
                         hovertemplate="%{x}: %{y:.1f} %<extra>APO</extra>"))
    bar.add_trace(go.Bar(x=m.STATES, y=100 * f_sel, name="With agonist (state colours)",
                         marker_color=[COLORS[s] for s in m.STATES],
                         hovertemplate="%{x}: %{y:.1f} %<extra>with agonist</extra>"))
    bar.update_layout(**{**BASE, "hovermode": "closest"}, barmode="group", bargap=0.3, bargroupgap=0.08,
                      height=380, yaxis=dict(title="% of receptors", range=[0, 105], gridcolor="#eee"))
    st.plotly_chart(bar, width="stretch")
    st.metric("Signalling activity", f"{100 * m.activity(f_sel, a2):.1f} %",
              delta=f"{100 * (m.activity(f_sel, a2) - m.activity(apo, a2)):+.1f} % vs APO")

with col2:
    st.markdown("**State distribution vs agonist concentration**")
    fig = go.Figure()
    for i, s in enumerate(m.STATES):
        fig.add_trace(go.Scatter(x=x_line, y=100 * f_line[:, i], mode="lines", name=s,
                                 line=dict(color=COLORS[s], width=2),
                                 hovertemplate=f"{s}: %{{y:.1f}} %<extra></extra>"))
    fig.add_vline(x=c_sel, line=dict(color="#666", dash="dot", width=1))
    fig.update_layout(**BASE, height=430, xaxis=LOGX, yaxis=dict(title="% of receptors", range=[-2, 102], gridcolor="#eee"))
    st.plotly_chart(fig, width="stretch")

st.markdown("**Concentration–response: signalling activity**")
fig2 = go.Figure()
fig2.add_trace(go.Scatter(x=x_pts, y=act_pts, mode="markers", name="Simulated measurement",
                          marker=dict(size=9, color=ACT_COLOR, line=dict(color="white", width=2)),
                          hovertemplate="[A]=%{x:.3g} nM: %{y:.1f} %<extra></extra>"))
if fit is not None:
    fig2.add_trace(go.Scatter(x=x_line, y=m.hill(x_line, *fit), mode="lines", name="Hill fit",
                              line=dict(color="#191919", width=2),
                              hovertemplate="fit: %{y:.1f} %<extra></extra>"))
fig2.add_vline(x=c_sel, line=dict(color="#666", dash="dot", width=1))
fig2.update_layout(**BASE, height=400, xaxis=LOGX, yaxis=dict(title="Activity (%)", gridcolor="#eee"))
st.plotly_chart(fig2, width="stretch")
if fit is not None:
    b, t, ec50, n = fit
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Fitted EC50", f"{ec50:.3g} nM")
    c2.metric("Emax (top)", f"{t:.1f} %")
    c3.metric("Basal (bottom)", f"{b:.1f} %")
    c4.metric("Hill slope", f"{n:.2f}")
    st.caption("The fit is a single Hill curve. When the steps happen at very different concentrations "
               "the true curve has several phases, so the fit is only an approximation (Hill slope < 1).")
else:
    st.info("Activity does not change with agonist for these settings, so there is nothing to fit.")

with st.expander("Data table"):
    df = pd.DataFrame(100 * m.distribution(x_pts, apo, eff, pot), columns=[f"{s} (%)" for s in m.STATES])
    df.insert(0, "Agonist concentration (nM)", x_pts)
    df["Activity (%)"] = act_pts
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "gpcr_simulation.csv", "text/csv")

with st.expander("Model and assumptions"):
    st.markdown(m.__doc__)
