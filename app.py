import base64
import re
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st

import importlib

import model as m

# Streamlit Cloud can keep an older version of model.py in memory after a git push;
# reloading it on every run guarantees app.py and model.py always match.
m = importlib.reload(m)

st.set_page_config(page_title="GPCR agonist simulation", layout="wide")

COLORS = {"S0": "#257de0", "S1": "#f47230", "S2": "#00b894", "S3": "#f2a600"}
RESP_COLOR = "#6a4ce2"
CAMP_COLORS = {"g": "#ee7fac", "ac": "#008a17", "camp": "#6a4ce2"}
GAP = 0.1                        # minimum spacing between potencies (log10 units)
ss = st.session_state
CONFIG_SIG = m.load_config()                    # re-read config/*.csv on every run
LMIN, LMAX = np.log10(m.POTENCY_MIN), np.log10(m.POTENCY_MAX)
P_STEP = 0.05                                   # potency grid in log10 units
P_GRID = [round(v * P_STEP, 2) for v in range(int(np.ceil(LMIN / P_STEP - 1e-9)),
                                              int(np.floor(LMAX / P_STEP + 1e-9)) + 1)]
LMIN, LMAX = P_GRID[0], P_GRID[-1]


C_GRID = [round(v * P_STEP, 2) for v in range(int(np.ceil(np.log10(m.CONC_MIN) / P_STEP - 1e-9)),
                                              int(np.floor(np.log10(m.CONC_MAX) / P_STEP + 1e-9)) + 1)]


def log_grid(vmin, vmax, step=0.1):
    return [round(i * step, 2) for i in range(int(np.ceil(np.log10(vmin) / step - 1e-9)),
                                              int(np.floor(np.log10(vmax) / step + 1e-9)) + 1)]


def snap_g(grid, v):
    return min(grid, key=lambda g: abs(g - v))


E_GRID = log_grid(m.CAMP["expression_min"], m.CAMP["expression_max"])
# typical intracellular cAMP sensor EC50 slider: log grid in µM (range from settings.csv, default 0.1 – 100 µM)
GLO_GRID = sorted(set(log_grid(m.CAMP.get("glosensor_ec50_min_uM", 0.1), m.CAMP.get("glosensor_ec50_max_uM", 100),
                               step=0.05) + [round(float(np.log10(m.CAMP["glosensor_ec50_uM"])), 4)]))   # preset exactly on the grid


def snap_c(v):
    return min(C_GRID, key=lambda g: abs(g - v))


def snap(v):
    return min(P_GRID, key=lambda g: abs(g - v))

st.markdown("""
<style>
/* ---------- general ---------- */
.block-container { padding-top: 2.2rem; padding-bottom: 2rem; max-width: 1900px; }
h1.app-title { font-size: 2.1rem; font-weight: 700; margin: 0 0 0.1rem; padding: 0; color: #191919; }
.app-sub { color: #666; font-size: 0.95rem; margin-bottom: 1.2rem; }
.sec-title { font-size: 1.15rem; font-weight: 650; color: #191919; margin: 0 0 0.2rem; }
.sec-sub { font-size: 0.85rem; color: #777; margin-bottom: 0.2rem; }
.card { display: flex; justify-content: space-between; align-items: center; gap: 0.8rem;
    border: 1px solid #e3e3e3; border-radius: 0.6rem; padding: 0.7rem 1rem; margin-bottom: 0.6rem;
    background: #fff; }
.card .k { font-size: 0.95rem; color: #444; line-height: 1.25; }
.card .k small { display: block; color: #888; font-size: 0.78rem; }
.card .v { font-size: 1.7rem; font-weight: 650; color: #191919; white-space: nowrap; }
.card .v small { font-size: 0.85rem; font-weight: 500; color: #0a8a2a; margin-left: 0.3rem; }
.hint { font-size: 0.8rem; color: #888; margin-top: -0.2rem; }

/* ---------- left control column in each tab ---------- */
[class*="st-key-ctl"] { background: #f5f5f2; border-radius: 0.7rem; padding: 0.4rem 1rem 0.8rem; }
[class*="st-key-ctl"] [data-testid="stVerticalBlock"] { gap: 0.25rem; }
[class*="st-key-ctl"] [data-testid="stSliderTickBar"] { display: none; }
[class*="st-key-ctl"] .stSlider { padding-top: 0.6rem; }
[class*="st-key-ctl"] .lbl { font-size: 1.275rem; line-height: 1.1; color: #191919; }
[class*="st-key-ctl"] .lbl .sub { font-size: 1.0rem; color: #777; }
[class*="st-key-ctl"] .note { font-size: 0.85rem; color: #555; line-height: 1.3; margin: 0.35rem 0 0.35rem; }
[class*="st-key-ctl"] .box-title { font-weight: 700; font-size: 1.15rem; margin: 0.6rem 0 0.6rem;
    border-bottom: 2px solid #257de0; padding-bottom: 0.15rem; color: #191919; }
[class*="st-key-ctl"] [data-testid="stMarkdownContainer"] p { margin-bottom: 0; }
[class*="st-key-ctl"] .apo-box { display: flex; justify-content: space-between; align-items: center;
    border: 1px solid #ccc; border-radius: 0.5rem; padding: 0.4rem 0.8rem; margin: 0.6rem 0 0.9rem; background: #fff;
    font-size: 1rem; }
[class*="st-key-ctl"] .apo-val { font-size: 1.6rem; font-weight: 650; }

/* ---------- tablets and phones (layout switches by screen width, desktop unchanged) ---------- */
@media (max-width: 1280px) {
  .block-container { padding-left: 1.2rem; padding-right: 1.2rem; }
  /* controls above the charts; result cards below the charts */
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-ctl"]),
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-lay_cards) { flex-wrap: wrap; }
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] [class*="st-key-ctl"]) > [data-testid="stColumn"],
  [data-testid="stHorizontalBlock"]:has(> [data-testid="stColumn"] .st-key-lay_cards) > [data-testid="stColumn"] {
      flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; }
  .st-key-lay_cards [data-testid="stMarkdownContainer"] {
      display: grid; grid-template-columns: repeat(auto-fit, minmax(250px, 1fr)); column-gap: 0.6rem; }
  /* sensitivity tabs: two panels per row */
  [class*="st-key-lay_sens"] [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  [class*="st-key-lay_sens"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex: 1 1 calc(50% - 1rem) !important; min-width: calc(50% - 1rem) !important; }
}
@media (max-width: 1000px) {
  /* tablets in portrait and phones: state bars and efficacy bars stacked */
  .st-key-lay_top_l [data-testid="stHorizontalBlock"] { flex-wrap: wrap; }
  .st-key-lay_top_l [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex: 1 1 100% !important; min-width: 100% !important; }
}
@media (max-width: 760px) {
  /* phones: one panel per row */
  [class*="st-key-lay_sens"] [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {
      flex: 1 1 100% !important; min-width: 100% !important; }
  h1.app-title { font-size: 1.6rem; }
  .card .v { font-size: 1.4rem; }
}
/* touch screens: no Plotly toolbar (it covers the charts and is hard to hit) */
@media (hover: none) { .modebar-container { display: none !important; } }
</style>""", unsafe_allow_html=True)


# ---------------------------------------------------------------- state helpers
def load_apo():
    for k, val in m.APO_PRESETS[ss.apo_preset].items():
        ss[k] = float(val)


def load_agent():
    for k, val in m.AGENT_PRESETS[ss.agent_preset].items():
        if k.startswith("p"):
            ss[k] = snap(float(np.log10(val)))
        else:
            ss[k] = float(np.clip(val, 0, 100))
    order_potency("p1")                             # enforce potency 1 < 2 < 3


def order_potency(key):
    """Keep potency 1 < potency 2 < potency 3 by pushing the other sliders."""
    keys = ["p1", "p2", "p3"]
    i = keys.index(key)
    ss[key] = snap(float(np.clip(ss[key], LMIN + i * GAP, LMAX - (2 - i) * GAP)))
    for j in range(i + 1, 3):
        ss[keys[j]] = snap(max(ss[keys[j]], ss[keys[j - 1]] + GAP))
    for j in range(i - 1, -1, -1):
        ss[keys[j]] = snap(min(ss[keys[j]], ss[keys[j + 1]] - GAP))


# First visit, or the config tables changed: (re)load the selected presets
if ss.get("config_sig") != CONFIG_SIG:
    ss.config_sig = CONFIG_SIG
    if ss.get("apo_preset") not in m.APO_PRESETS:
        ss.apo_preset = next(iter(m.APO_PRESETS))
    if ss.get("agent_preset") not in m.AGENT_PRESETS:
        ss.agent_preset = next(iter(m.AGENT_PRESETS))
    load_apo()
    load_agent()
    ss.conc = snap_c(ss.get("conc", 1.0))
    # start values from settings.csv: used on first visit, and re-applied whenever they are edited
    start = m.CAMP["expression_start"]
    if ss.get("start_sig") != start:
        ss.start_sig = start
        ss.expr = np.log10(start)
    ss.expr = snap_g(E_GRID, min(max(ss.expr, E_GRID[0]), E_GRID[-1]))
ss.expr_t1 = ss.expr   # GPCR expression slider on tab 1 mirrors the one on the cAMP tab (key "expr")
# GloSensor EC50 (log10 µM): start value from assumptions.csv, re-applied when that value changes
_glo_start = snap_g(GLO_GRID, np.log10(m.CAMP["glosensor_ec50_uM"]))
if ss.get("glo_sig") != _glo_start or ss.get("glo") not in GLO_GRID:
    ss.glo_sig = _glo_start
    ss.glo = _glo_start
ss.glo_t1 = ss.glo     # tab 1 copy of the GloSensor EC50 slider (key "glo" on the cAMP tab)


def _expr_from_t1():
    ss.expr = ss.expr_t1


def _glo_from_t1():
    ss.glo = ss.glo_t1


def fmt_glo(v):
    return fmt_conc(1000 * 10 ** v)


def _preset_tab1():
    """Preset button on tab 1: sliders back to the values of the selected GPCR and ligand, and
    GPCR expression and GloSensor EC50 back to their config start values. Drop-down choices stay."""
    load_apo()
    load_agent()
    ss.expr = snap_g(E_GRID, min(max(np.log10(m.CAMP["expression_start"]), E_GRID[0]), E_GRID[-1]))
    ss.glo = ss.glo_sig

# cAMP-cascade sliders: ranges from config/camp_sliders.csv, start values from config/assumptions.csv.
# A start value is (re)applied on first visit and whenever the CSV value or the slider range changes.
CS = pd.read_csv(m.CONFIG / "camp_sliders.csv")
CS_OPTS = {}
for r_ in CS.itertuples():
    n_ = int(round((float(r_.max) - float(r_.min)) / float(r_.step))) + 1
    opts_ = [float(f"{float(r_.min) + i * float(r_.step):.10g}") for i in range(n_)]
    CS_OPTS[r_.assumption] = opts_
    start_ = min(opts_, key=lambda o: abs(o - m.CAMP[r_.assumption]))
    sig_ = (start_, opts_[0], opts_[-1], len(opts_))
    if ss.get("cs_sig_" + r_.assumption) != sig_:
        ss["cs_sig_" + r_.assumption] = sig_
        ss["cp_" + r_.assumption] = start_
    elif ss.get("cp_" + r_.assumption) not in opts_:
        ss["cp_" + r_.assumption] = start_


def fmt_param(v):
    return f"{v:,.6g}"


# ---------------------------------------------------------------- controls
def row(label, sub=None, ratio=(2, 3)):
    """One compact control row: description on the left, control on the right."""
    c1, c2 = st.columns(ratio, vertical_alignment="center", gap="small")
    sub_html = f"<br><span class='sub'>{sub}</span>" if sub else ""
    c1.markdown(f"<div class='lbl'>{label}{sub_html}</div>", unsafe_allow_html=True)
    return c2


def fmt_nM(v):
    return fmt_conc(10 ** v)


def fmt_conc(nm, sig=2):
    """Concentration in nM -> readable text, switching to µM / mM for large values."""
    nm = float(f"{nm:.{sig}g}")
    if nm >= 1e6:
        return f"{nm / 1e6:g} mM"
    if nm >= 1e3:
        return f"{nm / 1e3:g} µM"
    return f"{nm:g} nM"


def fmol_mg(n):
    """Receptors per cell -> fmol per mg total cell protein (protein_per_cell_pg in assumptions.csv)."""
    return n / 6.02214076e8 / (m.CAMP["protein_per_cell_pg"] * 1e-9)


def fmt_fmol(n):
    v = float(f"{fmol_mg(n):.2g}")
    return f"{v:,g} fmol/mg"


def fmt_count(v):
    n = float(f"{10 ** v:.2g}")
    txt = f"{n / 1e6:g} M" if n >= 1e6 else (f"{n / 1e3:g} k" if n >= 1e3 else f"{n:g}")
    return f"{txt} ({fmt_fmol(10 ** v)})"


def gpcr_agent_controls():
    """GPCR and Agent controls (left column of the Overview tab)."""
    st.button("Preset", key="preset_t1", on_click=_preset_tab1,
              help="Put the sliders on this tab back to the values of the selected GPCR and ligand "
                   "(GPCR expression and sensor EC50 to their start values); the drop-down choices stay")
    st.markdown("<div class='box-title'>1 · GPCR</div>", unsafe_allow_html=True)
    row("GPCR").selectbox("GPCR", list(m.APO_PRESETS), key="apo_preset", on_change=load_apo,
                          label_visibility="collapsed")
    row("S0", "% total").slider("S0", 0.0, 100.0, step=1.0, key="s0", format="%.0f %%",
                                label_visibility="collapsed")
    row("S1", "% not S0").slider("S1", 0.0, m.REMAINING_MAX, step=1.0, key="s1r", format="%.0f %%",
                                 label_visibility="collapsed")
    row("S2", "% not S0/S1").slider("S2", 0.0, m.REMAINING_MAX, step=1.0, key="s2r", format="%.0f %%",
                                    label_visibility="collapsed")
    st.markdown("<div class='note'>S3 takes the rest.</div>", unsafe_allow_html=True)
    row("S2 activity", "% of S3").slider("S2 activity", 0.0, 100.0, step=1.0, key="a2", format="%.0f %%",
                                         label_visibility="collapsed")

    st.markdown(f"<div class='apo-box' title='% of theoretical maximum (all receptors in S3)'>"
                f"<span>APO intrinsic activity</span><span class='apo-val'>{apo_act:.3g} %</span></div>",
                unsafe_allow_html=True)
    row("GPCR expression", "receptors / cell").select_slider(
        "GPCR expression (tab 1)", options=E_GRID, key="expr_t1", format_func=fmt_count,
        on_change=_expr_from_t1, label_visibility="collapsed")
    row("Sensor EC50").select_slider(
        "Sensor EC50 (tab 1)", options=GLO_GRID, key="glo_t1", format_func=fmt_glo,
        on_change=_glo_from_t1, label_visibility="collapsed")

    st.markdown("<div class='box-title'>2 · Agent</div>", unsafe_allow_html=True)
    row("Ligand").selectbox("Ligand", list(m.AGENT_PRESETS), key="agent_preset", on_change=load_agent,
                            label_visibility="collapsed")
    for i in (1, 2, 3):
        row(f"ε<sub>{i}</sub>", f"(S{i-1} ⇌ S{i})").slider(f"ε{i}", 0.0, 100.0, step=1.0, key=f"e{i}",
                                                           format="%.0f %%", label_visibility="collapsed")
    e_tot = ss.e1 * ss.e2 * ss.e3 / 1e4
    st.markdown(f"<div class='apo-box' title='ε1 · ε2 · ε3: share of receptors in S3 at saturating agonist'>"
                f"<span>ε<sub>tot</sub> = ε<sub>1</sub>·ε<sub>2</sub>·ε<sub>3</sub></span>"
                f"<span class='apo-val'>{e_tot:.3g} %</span></div>", unsafe_allow_html=True)
    for i in (1, 2, 3):
        k = f"p{i}"
        row(f"Potency {i}", f"(S{i-1} ⇌ S{i})").select_slider(
            f"Potency {i}", options=P_GRID, key=k, format_func=fmt_nM,
            on_change=order_potency, args=(k,), label_visibility="collapsed")


def camp_controls():
    """GPCR expression and cascade parameters (left column of the cAMP cascade tab)."""
    st.markdown("<div class='box-title'>Cascade parameters</div>", unsafe_allow_html=True)

    def _reset_params():
        for k in CS_OPTS:
            ss["cp_" + k] = ss["cs_sig_" + k][0]       # start value from config/assumptions.csv
        ss.expr = snap_g(E_GRID, min(max(np.log10(m.CAMP["expression_start"]), E_GRID[0]), E_GRID[-1]))
        ss.glo = ss.glo_sig

    st.button("Reset", key="reset_params", on_click=_reset_params, help="Put all cascade sliders back to their preset values")
    row("GPCR expression", "receptors / cell").select_slider(
        "GPCR expression", options=E_GRID, key="expr", format_func=fmt_count, label_visibility="collapsed")
    row("Sensor EC50", "typical intracellular cAMP sensor").select_slider(
        "Sensor EC50", options=GLO_GRID, key="glo", format_func=fmt_glo, label_visibility="collapsed")
    for r in CS.itertuples():
        row(r.label, r.unit).select_slider(r.label, options=CS_OPTS[r.assumption], key="cp_" + r.assumption,
                                           format_func=fmt_param, label_visibility="collapsed")
    st.markdown("<div class='note'>Start values: config/assumptions.csv (GPCR expression: settings.csv) · ranges: config/camp_sliders.csv</div>",
                unsafe_allow_html=True)


# ---------------------------------------------------------------- compute
apo = m.apo_from_sliders(ss.s0, ss.s1r, ss.s2r)
a2 = ss.a2 / 100.0
apo_act = 100 * m.activity(apo, a2)
eff = np.array([ss.e1, ss.e2, ss.e3]) / 100.0
pot = 10 ** np.array([ss.p1, ss.p2, ss.p3])

lo, hi = np.log10(m.CONC_MIN), np.log10(m.CONC_MAX)   # 0.0001 .. 10,000 nM
x = np.logspace(lo, hi, 400)
f = m.distribution(x, apo, eff, pot)
act = 100 * m.activity(f, a2)                  # actual efficacy, % of theoretical maximum
receptors = 10 ** ss.expr
P = dict(m.CAMP)                                # cascade parameters for this run: CSV values + sliders
P.update({k: float(ss["cp_" + k]) for k in CS_OPTS})
P["glosensor_ec50_uM"] = float(10 ** ss.glo)     # GloSensor EC50 slider (tabs 1 and 2)
P["g_active_per_receptor"] = P["g_activation_rate_per_s"] * P["g_active_lifetime_s"]
INC = P["incubation_time_min"]
g_act, ac_cplx, camp, camp_steady = m.camp_cascade(act / 100, receptors, p=P)

c_sel = 10 ** ss.conc
f_sel = m.distribution(c_sel, apo, eff, pot)[0]
act_sel = 100 * m.activity(f_sel, a2)
_g, _c, _camp, _st = m.camp_cascade([act_sel / 100], receptors, p=P)
g_sel, ac_sel, camp_sel, steady_sel = float(_g[0]), float(_c[0]), float(_camp[0]), bool(_st[0])
glo = m.glosensor(camp, P)                      # typical intracellular cAMP sensor luminescence, fold over basal
glo_sel = float(m.glosensor(camp_sel, P))
EFFECT_NM = 1000 * P["camp_effect_threshold_uM"]   # cAMP level where the biological effect sets in
def _effect_segments(xs, cs, thr):
    """Agonist ranges where cAMP ≥ thr, edges interpolated on log scales; works for rising and falling cAMP."""
    xs, cs = np.asarray(xs, float), np.asarray(cs, float)
    on = cs >= thr
    lx, lc, lt = np.log10(xs), np.log10(np.maximum(cs, 1e-30)), np.log10(thr)

    def edge(i):                       # crossing between grid points i and i+1
        f = (lt - lc[i]) / (lc[i + 1] - lc[i]) if lc[i + 1] != lc[i] else 0.5
        return float(10 ** (lx[i] + f * (lx[i + 1] - lx[i])))
    segs, i, n = [], 0, len(xs)
    while i < n:
        if on[i]:
            j = i
            while j + 1 < n and on[j + 1]:
                j += 1
            x0 = float(xs[0]) if i == 0 else edge(i - 1)
            x1 = float(xs[-1]) if j == n - 1 else edge(j)
            segs.append((x0, x1, i == 0, j == n - 1))
            i = j + 1
        else:
            i += 1
    return segs


EFFECT_SEGS = _effect_segments(x, camp, EFFECT_NM)
EFFECT_FILL = "rgba(236,70,71,0.10)"


def _seg_text(x0, x1, at_lo, at_hi):
    if at_lo and at_hi:
        return "at all agonist concentrations"
    if at_lo:
        return f"up to {fmt_conc(x1)} agonist"
    if at_hi:
        return f"from {fmt_conc(x0)} agonist"
    return f"{fmt_conc(x0)}–{fmt_conc(x1)} agonist"


EFFECT_NAME = (f"cAMP ≥ {fmt_conc(EFFECT_NM)} (effect) " + ", ".join(_seg_text(*s_) for s_ in EFFECT_SEGS) if EFFECT_SEGS
               else f"cAMP ≥ {fmt_conc(EFFECT_NM)} (effect): not reached")


def add_effect_zone(fig, rows=(None,), layer="below"):
    """Shade agonist concentrations at which cAMP ≥ the effect threshold; one legend entry for it."""
    for r_ in rows:
        kw = dict(row=r_, col=1) if r_ else {}
        for x0, x1, at_lo, at_hi in EFFECT_SEGS:
            fig.add_vrect(x0=x0, x1=x1, fillcolor=EFFECT_FILL, line_width=0, layer=layer, **kw)
            for xe, is_end in ((x0, at_lo), (x1, at_hi)):
                if not is_end:
                    fig.add_vline(x=xe, line=dict(color="#d64545", width=1.5), **kw)
    fig.add_trace(go.Scatter(x=[None], y=[None], mode="markers", name=EFFECT_NAME, hoverinfo="skip",
                             marker=dict(symbol="square", size=14, color=EFFECT_FILL, line=dict(color="#d64545", width=1.5))),
                  **(dict(row=rows[-1], col=1) if rows[-1] else {}))

# ---------------------------------------------------------------- layout
# ---------------------------------------------------------------- phones: compact charts
_UA = (st.context.headers.get("User-Agent") or "") if hasattr(st, "context") else ""
PHONE = bool(re.search(r"iPhone|iPod|Android.*Mobile|Windows Phone", _UA))


def _phone_fig(fig):
    """On phones: narrow margins, one legend entry per line under the chart, fewer x ticks."""
    lay = fig.layout
    for t in fig.data:
        if t.name and t.name.startswith("Typical intracellular cAMP sensor"):
            t.name = "cAMP sensor" + t.name[len("Typical intracellular cAMP sensor"):].replace("<br>", " ")
    n_leg = sum(1 for t in fig.data if t.name and t.showlegend is not False)
    show_leg = lay.showlegend is not False and n_leg > 1
    for k in list(lay.to_plotly_json()):
        if k.startswith("xaxis") and getattr(lay[k], "type", None) == "log" and lay[k].dtick in (1, "1"):
            lay[k].dtick = 2
    multi = "yaxis2" in lay.to_plotly_json()          # subplot / dual-axis panels keep their own side margins
    side = {} if multi else dict(l=50, r=12)
    mt = lay.margin.t if lay.margin.t is not None else 20
    h = lay.height or 400
    if show_leg:
        extra = 18 * n_leg + 10
        fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=0.005, yref="container", yanchor="bottom",
                                      entrywidth=1, entrywidthmode="fraction", font=dict(size=11)),
                          margin=dict(**side, t=mt, b=70 + extra), height=h + extra - ((lay.margin.b or 0) - 70 if (lay.margin.b or 0) > 70 else 0))
    elif side:
        fig.update_layout(margin=side)
    return fig


def plot(where, fig, **kw):
    """st.plotly_chart, made compact on phones; unchanged on desktop and tablets."""
    if PHONE:
        fig = _phone_fig(go.Figure(fig))
    return where.plotly_chart(fig, **kw)


FONT = dict(family="Source Sans Pro, sans-serif", size=14, color="#333")


def card(label, value, sub=None, delta=None):
    sub_html = f"<small>{sub}</small>" if sub else ""
    delta_html = f"<small>{delta}</small>" if delta else ""
    return (f"<div class='card'><div class='k'>{label}{sub_html}</div>"
            f"<div class='v'>{value}{delta_html}</div></div>")


st.markdown("<h1 class='app-title'>GPCR agonist simulation</h1>"
            "<div class='app-sub'>Thermodynamic equilibrium model: how an agonist redistributes the receptor over "
            "states S0–S3. Agonist in large excess over receptor; concentrations in nM.</div>",
            unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs(["Overview of GPCR/Agent", "cAMP cascade", "Sensitivity EC50", "Sensitivity efficacy"],
                                 key="main_tabs",
                           on_change="rerun")   # lets the Sensitivity tab compute only while it is open
left1, main1 = tab1.columns([1, 3], gap="medium")
left2, main2 = tab2.columns([1, 3], gap="medium")
with left1.container(key="ctl_overview"):
    gpcr_agent_controls()
with left2.container(key="ctl_camp"):
    camp_controls()
    st.markdown(f"<div class='note'>Agonist concentration ({fmt_conc(c_sel)}) is set on the Overview tab.</div>",
                unsafe_allow_html=True)

HIGH_NM = float(m.CAMP.get("high_agonist_nM", 1e4))   # "high" agonist concentration for the maxima (10 µM)
_f_hi = m.distribution(HIGH_NM, apo, eff, pot)[0]
act_hi = 100 * m.activity(_f_hi, a2)                   # max GPCR activity, % of theoretical maximum
_camp_hi = float(m.camp_cascade([act_hi / 100], receptors, p=P)[2][0])
glo_hi = float(m.glosensor(_camp_hi, P))
app_eff = 100 * (glo_hi - 1) / (P["glosensor_fold_max"] - 1)   # apparent efficacy, % of the sensor's range
e_tot_pct = 100 * float(np.prod(eff))

top_l, top_r = main1.columns([8, 3], gap="small")
with top_l.container(border=True, key="lay_top_l"):
    col1, col1b = st.columns([5, 3], gap="large")
    with col1:
        st.select_slider("Agonist concentration", options=C_GRID, key="conc", format_func=fmt_nM)
        st.markdown(f"<div class='sec-title'>State distribution at {fmt_nM(ss.conc)}</div>"
                    "<div class='sec-sub'>Grey: APO (no agonist) · coloured: with agonist</div>",
                    unsafe_allow_html=True)
        bar = go.Figure()
        bar.add_trace(go.Bar(x=m.STATES, y=100 * apo, name="APO", marker_color="#cfcfcf",
                             marker_line=dict(color="white", width=2),
                             hovertemplate="%{x}: %{y:.2f} %<extra>APO</extra>"))
        bar.add_trace(go.Bar(x=m.STATES, y=100 * f_sel, name="With agonist",
                             marker_color=[COLORS[s_] for s_ in m.STATES], marker_line=dict(color="white", width=2),
                             hovertemplate="%{x}: %{y:.2f} %<extra>with agonist</extra>"))
        bar.update_layout(barmode="group", bargap=0.35, bargroupgap=0.06, height=300, plot_bgcolor="white",
                          paper_bgcolor="white", font=FONT, showlegend=False,
                          margin=dict(l=10, r=10, t=10, b=10),
                          yaxis=dict(title="% of receptors", range=[0, 105], gridcolor="#eee", zeroline=False))
        plot(st, bar, width="stretch")
        st.markdown(card("Total GPCR activity, % of theoretical maximum", f"{act_sel:.1f} %",
                         sub=f"at {fmt_nM(ss.conc)} agonist", delta=f"{act_sel - apo_act:+.1f} vs APO"),
                    unsafe_allow_html=True)
    with col1b:
        st.markdown(f"<div class='sec-title'>Efficacy at {fmt_conc(HIGH_NM)} agonist</div>"
                    "<div class='sec-sub'>ε<sub>tot</sub> = ε<sub>1</sub>·ε<sub>2</sub>·ε<sub>3</sub>; "
                    "GPCR activity, % of theoretical maximum; apparent efficacy = typical intracellular cAMP sensor signal, "
                    "% of the sensor's full range</div>", unsafe_allow_html=True)
        eb = go.Figure(go.Bar(
            x=["ConfoSeq<br>ε<sub>tot</sub>", "max GPCR<br>activity", "apparent<br>Efficacy"],
            y=[e_tot_pct, act_hi, app_eff], marker_color=["#555555", "#000000", "#c2185b"],
            marker_line=dict(color="white", width=2), text=[f"{v:.3g} %" for v in (e_tot_pct, act_hi, app_eff)],
            textposition="outside", cliponaxis=False,
            customdata=[f"ε1·ε2·ε3", f"at {fmt_conc(HIGH_NM)} agonist",
                        f"{glo_hi:,.3g}-fold over basal, cAMP {fmt_conc(_camp_hi)}"],
            hovertemplate="%{y:.3g} % (%{customdata})<extra></extra>"))
        eb.update_layout(height=300, bargap=0.35, plot_bgcolor="white", paper_bgcolor="white", font=FONT,
                         showlegend=False, margin=dict(l=10, r=10, t=10, b=10),
                         yaxis=dict(title="%", range=[0, 112], gridcolor="#eee", zeroline=False))
        plot(st, eb, width="stretch")
with top_r.container(border=True, key="lay_cards"):
    e_act = m.ec50(x, act)
    e_prod = m.ec50(x, camp)                  # cAMP produced (concentration after incubation)
    html = ""
    html += card("EC50, GPCR activation", f"{e_act:.3g} nM" if e_act else "–",
                 sub=None if e_act else "none or biphasic")
    html += card("EC50, cAMP production", f"{e_prod:.3g} nM" if e_prod else "–",
                 sub="of the cAMP concentration curve" if e_prod else "flat or biphasic")
    e_glo = m.ec50(x, glo)
    html += card("EC50, typical intracellular cAMP sensor (apparent)", f"{e_glo:.3g} nM" if e_glo else "–",
                 sub=(f"signal {glo_sel:,.3g}-fold over basal here, max {float(glo.max()):,.3g}-fold"
                      if e_glo else "flat or biphasic"))
    html += card("cAMP concentration", fmt_conc(camp_sel, 3),
                 sub=f"after {INC:g} min, steady state" if steady_sel else f"⚠ after {INC:g} min, no steady state")
    st.markdown(html, unsafe_allow_html=True)

# Two stacked charts with identical x-axes. Fixed margins keep the plot areas aligned.
MARGIN = dict(l=80, r=90, t=20, b=10)   # r leaves room for the right-hand axis of the combined cascade chart
XAX = dict(type="log", range=[lo, hi], exponentformat="power", showgrid=True, gridcolor="#eee",
           title="Agonist concentration (nM)", dtick=1)
LEGEND_BELOW = dict(orientation="h", x=0.5, xanchor="center", y=-0.22, yanchor="top", font=dict(size=13))
vline = dict(x=c_sel, line=dict(color="#888", dash="dot", width=1.2))

box2 = main1.container(border=True)   # concentration–response shown above the state distribution
box1 = main1.container(border=True)
box1.markdown("<div class='sec-title'>State distribution vs agonist concentration</div>", unsafe_allow_html=True)
fig1 = go.Figure()
for i, s in enumerate(m.STATES):
    fig1.add_trace(go.Scatter(x=x, y=100 * f[:, i], mode="lines", name=s, line=dict(color=COLORS[s], width=2.5),
                              hovertemplate=f"{s}: %{{y:.2f}} %<extra></extra>"))
fig1.add_vline(**vline)
fig1.update_layout(height=400, plot_bgcolor="white", paper_bgcolor="white", font=FONT, hovermode="x unified",
                   margin=MARGIN,
                   xaxis=XAX, yaxis=dict(title="% of receptors", range=[-2, 102], gridcolor="#eee", automargin=False),
                   legend=LEGEND_BELOW)
plot(box1, fig1, width="stretch")

box2.markdown("<div class='sec-title'>Concentration–response</div>"
              "<div class='sec-sub'>Total response and the contributions of receptors in S2 and S3; cAMP (purple) as % of its own maximum, as in the combined cascade chart; typical intracellular cAMP sensor luminescence (dashed, background-subtracted) as % of its maximum</div>",
              unsafe_allow_html=True)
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
_camp_max2 = float(np.max(camp))                # cAMP as % of its own maximum, as in "cAMP cascade, combined"
fig2.add_trace(go.Scatter(x=x, y=100 * camp / _camp_max2 if _camp_max2 > 0 else 0 * camp, customdata=camp,
                          mode="lines", name=f"cAMP (% of max, {fmt_conc(_camp_max2)})",
                          line=dict(color=CAMP_COLORS["camp"], width=2.5),
                          hovertemplate="cAMP: %{y:.1f} % of max (%{customdata:,.3s} nM)<extra></extra>"))
_glo_rng = float(glo.max() - glo.min())         # typical intracellular cAMP sensor signal, background-subtracted, % of its maximum
fig2.add_trace(go.Scatter(x=x, y=100 * (glo - glo.min()) / _glo_rng if _glo_rng > 0 else 0 * glo, customdata=glo,
                          mode="lines", name=f"Typical intracellular cAMP sensor<br>(% of max, {float(glo.max()):,.3g}-fold)",
                          line=dict(color="#c2185b", width=2.5, dash="dash"),
                          hovertemplate="cAMP sensor: %{y:.1f} % of max (%{customdata:,.3g}-fold)<extra></extra>"))
add_effect_zone(fig2, layer="above")   # drawn over the S2/S3 fills, light enough to keep them visible
fig2.add_vline(**vline)
fig2.update_layout(height=490, plot_bgcolor="white", paper_bgcolor="white", font=FONT, hovermode="x unified",
                   margin=MARGIN | dict(b=130), xaxis=XAX,   # room below the axis title for up to three legend rows
                   yaxis=dict(title="Response (% of theoretical maximum)", range=[-2, 102], gridcolor="#eee",
                              automargin=False),
                   legend={**LEGEND_BELOW, "traceorder": "normal", "yref": "container", "y": 0.01, "yanchor": "bottom",
                           "entrywidth": 0.5, "entrywidthmode": "fraction"})   # two entries per row, three rows
plot(box2, fig2, width="stretch")

box5 = main2.container(border=True)   # order on the cAMP tab: scheme, combined, absolute values
box4 = main2.container(border=True)
box3 = main2.container(border=True)
box3.markdown("<div class='sec-title'>cAMP cascade absolute values</div>"
              f"<div class='sec-sub'>Per cell and as concentration (nM, cell volume {P['cell_volume_pL']:g} pL), for the receptor activity at each agonist concentration; cAMP after {INC:g} min incubation (steady state where reached) · "
              f"{receptors:,.0f} receptors/cell ({fmt_fmol(receptors)})</div>", unsafe_allow_html=True)
HEADROOM = 1.25   # every y-axis runs to 125 % of its panel's maximum, so the panels separate visually
fig3 = make_subplots(rows=5, cols=1, shared_xaxes=True, vertical_spacing=0.05,
                     specs=[[{"secondary_y": True}], [{}], [{"secondary_y": True}], [{}], [{}]])
_nm = m.nm_per_molecule(P)                       # nM per molecule per cell
_gs_tot, _ac_tot = P["gs_copies_per_cell"], P["ac_copies_per_cell"]
# Each row: list of (values, trace name, colour, dash), y-axis title, unit, hover format
ROWS3 = [
    ([(g_act, "Active G proteins", CAMP_COLORS["g"], "solid")], "Active G proteins", "per cell", ",.3s"),   # + % axis
    ([(g_act * _nm, "Active Gαs", CAMP_COLORS["g"], "solid"),
      ((_gs_tot - g_act) * _nm, "Inactive Gαs", CAMP_COLORS["g"], "dash")], "Gαs", "nM", ",.4s"),
    ([(ac_cplx, "G protein / AC complexes", CAMP_COLORS["ac"], "solid")], "G protein / AC complexes", "per cell", ",.3s"),
    ([(ac_cplx * _nm, "Gαs / AC complexes", CAMP_COLORS["ac"], "solid"),
      ((_ac_tot - ac_cplx) * _nm, "Free AC", CAMP_COLORS["ac"], "dash")], "AC", "nM", ",.3s"),
    ([(camp, "cAMP", CAMP_COLORS["camp"], "solid")], "cAMP", "nM", ",.3s"),
]
for r, (traces, ytitle, unit, hfmt) in enumerate(ROWS3, start=1):
    for yv, name, col, dash in traces:
        fig3.add_trace(go.Scatter(x=x, y=yv, mode="lines", name=name, line=dict(color=col, width=2.5, dash=dash),
                                  showlegend=False,
                                  hovertemplate=f"{name}: %{{y:{hfmt}}} {unit}<extra></extra>"), row=r, col=1)
    if len(traces) > 1:   # direct labels at the left end: upper line labelled below it, lower line above it
        y0 = [float(t[0][0]) for t in traces]
        for (yv, name, col, dash), yl in zip(traces, y0):
            upper = yl == max(y0)
            fig3.add_annotation(x=lo + 0.15, y=yl, text=name, showarrow=False, xanchor="left",
                                yanchor="top" if upper else "bottom", yshift=-4 if upper else 4,
                                font=dict(size=13, color="#333"), row=r, col=1)
    fig3.add_vline(row=r, col=1, **vline)
    fig3.update_yaxes(title=dict(text=f"{ytitle}<br><sub>{unit}</sub>", font=dict(size=13)), row=r, col=1,
                      gridcolor="#eee", automargin=False, tickformat="~s", secondary_y=False,
                      range=[0, HEADROOM * max(max(float(np.max(t[0])) for t in traces), 1e-9)])
# Right-hand axes: the same counts as % of all Gαs (row 1) and of all AC (row 3). Both axes get matching
# ranges, so the right axis is an exact rescaling of the left one and the line reads on either.
for r, yv, tot, ttl in [(1, g_act, _gs_tot, "% of all Gαs active"), (3, ac_cplx, _ac_tot, "% of AC in complex")]:
    top = max(float(np.max(yv)), 1.0) * HEADROOM
    fig3.add_trace(go.Scatter(x=x, y=100 * yv / tot, mode="lines", line=dict(width=0), opacity=0,
                              showlegend=False, hoverinfo="skip"), row=r, col=1, secondary_y=True)
    fig3.update_yaxes(range=[0, top], row=r, col=1, secondary_y=False)
    fig3.update_yaxes(range=[0, 100 * top / tot], row=r, col=1, secondary_y=True, showgrid=False,
                      title=dict(text=ttl, font=dict(size=13)), ticksuffix=" %", automargin=False,
                      tickmode="auto", nticks=6, tickformat=".3~g")
fig3.update_xaxes(type="log", range=[lo, hi], exponentformat="power", showgrid=True, gridcolor="#eee", dtick=1)
fig3.update_xaxes(title="Agonist concentration (nM)", row=5, col=1)
fig3.update_layout(height=1080, plot_bgcolor="white", paper_bgcolor="white", font=FONT, hovermode="x unified",
                   margin=MARGIN | dict(b=70), showlegend=True,   # lines labelled directly; legend: effect zone only
                   legend=LEGEND_BELOW | dict(yref="container", y=0.01, yanchor="bottom"))
add_effect_zone(fig3, rows=(1, 2, 3, 4, 5))
plot(box3, fig3, width="stretch")
if (~camp_steady).any():
    box3.caption(f"⚠ At the highest agonist concentrations cAMP production reaches the total PDE capacity "
                 f"({m.camp_derived(P)['vmax_nM_s']:,.0f} nM/s), so cAMP has not reached a steady state; the value "
                 f"after {INC:g} min is shown and would keep rising.")

# Same cascade in one chart: G proteins and complexes as % of their totals (left), cAMP in nM (right)
# Each line normalised to its own maximum over the concentration range (% of maximum)
def _norm(v):
    vmax = float(np.max(v))
    return (100 * v / vmax if vmax > 0 else np.zeros_like(v)), vmax


g_n, g_max = _norm(g_act)
c_n, c_max = _norm(ac_cplx)
camp_n, camp_max = _norm(camp)
act_n, act_max = _norm(act)
box4.markdown("<div class='sec-title'>cAMP cascade, combined</div>"
              f"<div class='sec-sub'>Each line as % of its own maximum: GPCR activation, dotted (max {act_max:.1f} %), active G proteins (max {g_max:,.0f}/cell), "
              f"G protein / AC complexes (max {c_max:,.0f}/cell), cAMP after {INC:g} min (max {fmt_conc(camp_max)}), "
              f"typical intracellular cAMP sensor, dashed, background-subtracted (max {float(glo.max()):,.3g}-fold over basal) · "
              f"{receptors:,.0f} receptors/cell ({fmt_fmol(receptors)})</div>", unsafe_allow_html=True)
fig4 = go.Figure()
fig4.add_trace(go.Scatter(x=x, y=act_n, customdata=act, mode="lines", name="GPCR activation",
                          line=dict(color="#222", width=2, dash="dot"), legendrank=1,
                          hovertemplate="GPCR activation: %{y:.1f} % (%{customdata:.1f} % total)<extra></extra>"))
for yv, absv, name, col, fmt in [(g_n, g_act, "Active G proteins", CAMP_COLORS["g"], "%{customdata:,.0f}/cell"),
                                 (c_n, ac_cplx, "G protein / AC complexes", CAMP_COLORS["ac"], "%{customdata:,.0f}/cell"),
                                 (camp_n, camp, "cAMP", CAMP_COLORS["camp"], "%{customdata:,.3s} nM")]:
    fig4.add_trace(go.Scatter(x=x, y=yv, customdata=absv, mode="lines", name=name, line=dict(color=col, width=2.5),
                              hovertemplate=f"{name}: %{{y:.1f}} % ({fmt})<extra></extra>"))
fig4.add_trace(go.Scatter(x=x, y=100 * (glo - glo.min()) / _glo_rng if _glo_rng > 0 else 0 * glo, customdata=glo,
                          mode="lines", name="Typical intracellular cAMP sensor", line=dict(color="#c2185b", width=2.5, dash="dash"),
                          hovertemplate="cAMP sensor: %{y:.1f} % (%{customdata:,.3g}-fold over basal)<extra></extra>"))
fig4.data = fig4.data[1:] + fig4.data[:1]   # draw the dotted GPCR line on top; legendrank keeps it first in the legend
fig4.add_vline(**vline)
add_effect_zone(fig4)
fig4.update_layout(height=460, plot_bgcolor="white", paper_bgcolor="white", font=FONT, hovermode="x unified",
                   margin=MARGIN | dict(b=70), xaxis=XAX, legend=LEGEND_BELOW | dict(yref="container", y=0.01, yanchor="bottom"),
                   yaxis=dict(title="% of maximum", range=[-2, 102], gridcolor="#eee", automargin=False))
plot(box4, fig4, width="stretch")

# Schematic of the cAMP cascade, drawn from the live config values and the current settings
def cascade_svg():
    c, d, npm = P, m.camp_derived(P), m.nm_per_molecule(P)
    esc = lambda t: str(t).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")
    out = []
    def box(x, y, w, h, col, title, params, now):
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='{h}' rx='10' fill='white' stroke='{col}' stroke-width='2.5'/>")
        out.append(f"<rect x='{x}' y='{y}' width='{w}' height='34' rx='10' fill='{col}'/>"
                   f"<rect x='{x}' y='{y + 24}' width='{w}' height='10' fill='{col}'/>")
        out.append(f"<text x='{x + w / 2}' y='{y + 23}' text-anchor='middle' font-size='16' font-weight='700' fill='white'>{esc(title)}</text>")
        ty = y + 56
        for line in params:
            txt = re.sub(r"ε_(\w+)", r"ε<tspan baseline-shift='sub' font-size='10'>\1</tspan>", esc(line))   # ε subscripts
            out.append(f"<text x='{x + 12}' y='{ty}' font-size='13' fill='#555'>{txt}</text>"); ty += 19
        ty = y + h - 14 - 19 * (len(now) - 1)
        for line in now:
            out.append(f"<text x='{x + 12}' y='{ty}' font-size='14' font-weight='700' fill='{col}'>{esc(line)}</text>"); ty += 19
    def arrow(x1, y1, x2, y2, label=None):
        out.append(f"<line x1='{x1}' y1='{y1}' x2='{x2}' y2='{y2}' stroke='#555' stroke-width='2' marker-end='url(#ah)'/>")
        if label:
            out.append(f"<text x='{(x1 + x2) / 2}' y='{min(y1, y2) - 8}' text-anchor='middle' font-size='12' fill='#777'>{esc(label)}</text>")
    W, H, Y, BH = 1200, 520, 6, 270
    bw, xs = 250, [10, 320, 630, 940]
    rstar = receptors * act_sel / 100
    # Agonist: preset name (flagged if the sliders were moved off the preset), its potencies and efficacies
    pre = m.AGENT_PRESETS.get(ss.agent_preset, {})
    same = pre and all(abs(ss[f"e{i}"] - float(np.clip(pre[f"e{i}"], 0, 100))) < 0.5 and
                       abs(ss[f"p{i}"] - snap(float(np.log10(pre[f"p{i}"])))) < 1e-6 for i in (1, 2, 3))
    agent_name = ss.agent_preset + ("" if same else " (modified)")
    box(xs[0], Y, bw, BH, "#333", "Receptor", [
        f"{receptors:,.0f} per cell ({fmt_fmol(receptors)})", f"Intrinsic efficacy (APO): {apo_act:.3g} %",
        f"Agonist: {agent_name}"] +
        [f"Potency {i}: {fmt_conc(pot[i - 1])} · ε_{i}: {100 * eff[i - 1]:.0f} %" for i in (1, 2, 3)] +
        [f"ε_tot (ε_1·ε_2·ε_3): {100 * float(np.prod(eff)):.3g} %",
         f"Agonist concentration: {fmt_conc(c_sel)}"],
        [f"activity {act_sel:.1f} %", f"= {rstar:,.0f} active / cell"])
    box(xs[1], Y, bw, BH, CAMP_COLORS["g"], "Gαs", [
        f"{c['gs_copies_per_cell']:,.0f} per cell ({d['gs_nM']:,.0f} nM)",
        f"{c['g_activation_rate_per_s']:g} activated/s per receptor", f"active for {c['g_active_lifetime_s']:g} s",
        f"→ {c['g_active_per_receptor']:g} Gαs* per active receptor"],
        [f"{g_sel:,.0f} active", f"({100 * g_sel / c['gs_copies_per_cell']:.1f} % of Gαs)"])
    box(xs[2], Y, bw, BH, CAMP_COLORS["ac"], "Gαs / AC complex", [
        f"AC {c['ac_copies_per_cell']:,.0f} per cell ({d['ac_nM']:,.1f} nM)", "(AC3 + AC9 + AC6)",
        f"Kd(Gαs·AC) {c['gas_ac_kd_nM']:g} nM", "mass action, exact quadratic"],
        [f"{ac_sel:,.0f} complexes", f"({100 * ac_sel / c['ac_copies_per_cell']:.1f} % of AC)"])
    box(xs[3], Y, bw, BH, CAMP_COLORS["camp"], "cAMP", [
        f"AC kcat {c['ac_kcat_per_s']:g}/s", f"Km(ATP) {fmt_conc(1000 * c['ac_km_atp_uM'], 3)}", f"ATP {fmt_conc(1000 * c['atp_uM'])}, Ki(cAMP) {fmt_conc(1000 * c['ac_ki_camp_uM'])}", f"→ {d['ac_rate0']:.1f} cAMP/s per complex",
        f"incubation {INC:g} min"],
        [f"{fmt_conc(camp_sel)}" + ("" if steady_sel else " (rising)"), f"{ac_sel * float(m.ac_rate(camp_sel, P)) * npm:,.0f} nM/s made"])
    for i in range(3):
        arrow(xs[i] + bw + 2, Y + BH / 2, xs[i + 1] - 4, Y + BH / 2)
    # PDEs
    px, py, pw = xs[1], Y + BH + 70, xs[3] + bw - xs[1]
    rows = list(zip(c["pde_names"], c["pde_copies"], c["pde_kcat"], c["pde_km_nM"]))
    ph = 60 + 20 * ((len(rows) + 1) // 2)
    out.append(f"<rect x='{px}' y='{py}' width='{pw}' height='{ph}' rx='10' fill='white' stroke='#c0392b' stroke-width='2.5'/>")
    out.append(f"<text x='{px + 12}' y='{py + 24}' font-size='16' font-weight='700' fill='#c0392b'>PDEs (cAMP → AMP)</text>")
    out.append(f"<text x='{px + pw - 12}' y='{py + 24}' text-anchor='end' font-size='13' fill='#555'>"
               f"{c['pde_copies'].sum():,.0f} per cell · capacity {d['vmax_nM_s']:,.0f} nM/s · t½ at low cAMP {d['half_life_s']:.1f} s</text>")
    hy = float(sum(v * camp_sel / (k + camp_sel) for v, k in zip(c["pde_kcat"] * c["pde_copies"] * npm, c["pde_km_nM"])))
    for j, (n, cp, kc, km) in enumerate(rows):
        cx, cy = px + 12 + (j % 2) * pw / 2, py + 48 + 20 * (j // 2)
        out.append(f"<text x='{cx}' y='{cy}' font-size='13' fill='#555'><tspan font-weight='700' fill='#333'>{esc(n)}</tspan>"
                   f"  {cp:,.0f}/cell · kcat {kc:g}/s · Km {km / 1000:g} µM</text>")
    out.append(f"<text x='{px + 12}' y='{py + ph - 10}' font-size='14' font-weight='700' fill='#c0392b'>now hydrolysing {hy:,.0f} nM/s</text>")
    arrow(xs[3] + bw / 2, Y + BH + 2, xs[3] + bw / 2, py - 4)
    out.append(f"<text x='{xs[3] + bw / 2 - 8}' y='{Y + BH + 40}' text-anchor='end' font-size='12' fill='#777'>hydrolysis (Michaelis–Menten per PDE)</text>")
    # footer
    fy = py + ph + 34
    out.append(f"<text x='10' y='{fy}' font-size='12' fill='#777'>Per HEK293T cell, volume {c['cell_volume_pL']:g} pL "
               f"(1 molecule/cell = {npm * 1000:.2f} pM). Copy numbers: OpenCell (Cho et al., Science 2022). "
               f"Bold values: at the selected agonist concentration.</text>")
    out.append(f"<text x='10' y='{fy + 18}' font-size='12' fill='#777'>Parameters: sliders on this tab "
               f"(start values in config/assumptions.csv), PDEs in config/pdes.csv.</text>")
    H = fy + 32
    return (f"<svg viewBox='0 0 {W} {H}' width='100%' xmlns='http://www.w3.org/2000/svg' "
            f"style='font-family: \"Source Sans Pro\", Helvetica, Arial, sans-serif'><defs><marker id='ah' markerWidth='10' markerHeight='10' refX='9' refY='5' "
            f"orient='auto'><path d='M0,0 L10,5 L0,10 z' fill='#555'/></marker></defs>" + "".join(out) + "</svg>")


box5.markdown(f"<div class='sec-title'>cAMP cascade: scheme and assumptions</div>"
              f"<div class='sec-sub'>At {fmt_conc(c_sel)} agonist · {receptors:,.0f} receptors/cell ({fmt_fmol(receptors)})</div>", unsafe_allow_html=True)
_svg = base64.b64encode(cascade_svg().encode()).decode()
box5.markdown(f"<img src='data:image/svg+xml;base64,{_svg}' style='width:100%' alt='cAMP cascade scheme'/>",
              unsafe_allow_html=True)

# ---------------------------------------------------------------- sensitivity tab
@st.cache_data(show_spinner=False, max_entries=64)
def sensitivity(params, act_curve, receptors_now, key, values):
    """EC50s (nM) of the cAMP concentration curve and of the typical intracellular cAMP sensor signal for each value of one
    parameter, all others fixed. Returns (cAMP EC50s, GloSensor EC50s)."""
    xs_ = np.logspace(lo, hi, len(act_curve))
    p_ = {k_: (np.asarray(v_, dtype=float) if isinstance(v_, tuple) else v_) for k_, v_ in params}
    camp_k = m.camp_sweep(np.asarray(act_curve), receptors_now, key, values, p=p_)
    return ([m.ec50(xs_, row_) for row_ in camp_k],
            [m.ec50(xs_, m.glosensor(row_, p_)) for row_ in camp_k])


SENS_N = 120                                     # agonist concentrations per curve (sensitivity tab)


def sens_panels():
    """Panels of both sensitivity tabs: (key, label, unit, x values, current value); GPCR, Gαs, AC first."""
    panels = [("receptors", "GPCR expression", f"receptors / cell; 10⁴ = {fmt_fmol(1e4)}", [10 ** v for v in E_GRID[::max(1, len(E_GRID) // 16)]], receptors)]
    top_row = ["gs_copies_per_cell", "ac_copies_per_cell"]   # first row: GPCR, Gαs, AC expression
    for r in sorted(CS.itertuples(), key=lambda r_: (top_row.index(r_.assumption) if r_.assumption in top_row else 99)):
        opts = CS_OPTS[r.assumption]
        vals = list(np.linspace(opts[0], opts[-1], min(len(opts), 16)))
        panels.append((r.assumption, r.label, r.unit, vals, P[r.assumption]))
    return panels


def params_cache_key():
    k = tuple(sorted((k_, v_) for k_, v_ in P.items() if np.isscalar(v_) and not isinstance(v_, str)))
    return k + tuple((k_, tuple(np.atleast_1d(P[k_]).tolist())) for k_ in ("pde_copies", "pde_kcat", "pde_km_nM"))


def sens_xaxis(key_, label_, unit_):
    return dict(title=f"{label_} ({unit_})", type="log" if key_ == "receptors" else "linear",
                gridcolor="#eee", exponentformat="power" if key_ == "receptors" else "none",
                tickformat="~s" if key_ != "receptors" else None, dtick=1 if key_ == "receptors" else None)
with tab3:
    st.markdown("<div class='sec-sub'>EC50 of GPCR activation, of cAMP production and of the typical intracellular cAMP sensor signal as each parameter is varied over "
                "the range of its slider on the cAMP cascade tab, all other parameters at their current values "
                "(dotted line). GPCR activation does not depend on the cascade parameters, so its EC50 is flat. "
                "Typical intracellular cAMP sensor: apparent EC50 of the simulated luminescence (sensor EC50 and range in config/assumptions.csv).</div>",
                unsafe_allow_html=True)
    if tab3.open:
        xs_s = np.logspace(lo, hi, SENS_N)
        act_s = m.activity(m.distribution(xs_s, apo, eff, pot), a2)
        e_act_s = m.ec50(xs_s, act_s)
        params_key = params_cache_key()
        panels = sens_panels()
        cols = st.container(key="lay_sens_ec50").columns(3, gap="medium")
        with st.spinner("Computing EC50 sweeps …"):
            for i, (key_, label_, unit_, vals_, now_) in enumerate(panels):
                e_camp_s, e_glo_s = sensitivity(params_key, tuple(np.round(act_s, 12)), receptors, key_, tuple(vals_))
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=vals_, y=[e_act_s] * len(vals_), mode="lines", name="EC50, GPCR activation",
                                         line=dict(color="#000", width=2, dash="dash"),
                                         hovertemplate="GPCR activation: %{y:.3g} nM<extra></extra>"))
                fig.add_trace(go.Scatter(x=vals_, y=[v if v else None for v in e_camp_s], mode="lines+markers",
                                         name="EC50, cAMP production", line=dict(color=CAMP_COLORS["camp"], width=2.5),
                                         marker=dict(size=5), hovertemplate="cAMP production: %{y:.3g} nM<extra></extra>"))
                fig.add_trace(go.Scatter(x=vals_, y=[v if v else None for v in e_glo_s], mode="lines+markers",
                                         name="EC50, typical intracellular cAMP sensor (apparent)",
                                         line=dict(color="#c2185b", width=2, dash="dash"), marker=dict(size=4),
                                         hovertemplate="cAMP sensor: %{y:.3g} nM<extra></extra>"))
                fig.add_vline(x=now_, line=dict(color="#888", dash="dot", width=1.2))
                fig.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white", font=dict(FONT, size=12),
                                  margin=dict(l=60, r=15, t=20, b=10), showlegend=True, hovermode="x unified",
                                  legend=dict(orientation="h", x=0, y=1.12, yanchor="bottom", font=dict(size=11)),
                                  xaxis=dict(title=f"{label_} ({unit_})", type="log" if key_ == "receptors" else "linear",
                                             gridcolor="#eee", exponentformat="power" if key_ == "receptors" else "none",
                                             tickformat="~s" if key_ != "receptors" else None),
                                  yaxis=dict(title="EC50 (nM)", type="log", range=[-3, 3], dtick=1, gridcolor="#eee",
                                             exponentformat="power"))   # 0.001 – 1000 nM on every panel
                with cols[i % 3].container(border=True):
                    st.markdown(f"<div class='sec-title'>{label_}</div>", unsafe_allow_html=True)
                    plot(st, fig, width="stretch", key=f"sens_{key_}")
        # typical intracellular cAMP sensor response curve: luminescence vs cAMP, 10 nM – 1 mM (parameters: config/assumptions.csv)
        c_glo = np.logspace(1, 6, 250)
        f_glo = m.glosensor(c_glo, P)
        k_glo = 1000 * P["glosensor_ec50_uM"]
        figg = go.Figure()
        figg.add_trace(go.Scatter(x=c_glo, y=f_glo, mode="lines", name="Typical intracellular cAMP sensor", line=dict(color="#c2185b", width=2.5),
                                  hovertemplate="cAMP %{x:,.3s} nM: %{y:,.3g}-fold<extra></extra>"))
        figg.add_trace(go.Scatter(x=[k_glo], y=[float(m.glosensor(k_glo, P))], mode="markers",
                                  name=f"EC50 {fmt_conc(k_glo)}", marker=dict(color="#c2185b", size=9, symbol="diamond"),
                                  hovertemplate="EC50: %{x:,.3s} nM<extra></extra>"))
        figg.add_vline(x=EFFECT_NM, line=dict(color="#d64545", width=1.5))
        figg.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"effect threshold {fmt_conc(EFFECT_NM)}",
                                  line=dict(color="#d64545", width=1.5)))
        figg.add_vline(x=float(camp.max()), line=dict(color=CAMP_COLORS["camp"], dash="dot", width=1.5))
        figg.add_trace(go.Scatter(x=[None], y=[None], mode="lines", name=f"max cAMP now {fmt_conc(float(camp.max()))}",
                                  line=dict(color=CAMP_COLORS["camp"], dash="dot", width=1.5)))
        figg.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white", font=dict(FONT, size=12),
                           margin=dict(l=60, r=15, t=20, b=10), showlegend=True, hovermode="x unified",
                           legend=dict(orientation="h", x=0, y=1.12, yanchor="bottom", font=dict(size=11)),
                           xaxis=dict(title="cAMP (nM)", type="log", range=[1, 6], dtick=1, gridcolor="#eee",
                                      exponentformat="power"),
                           yaxis=dict(title="Luminescence (fold over basal)", gridcolor="#eee", rangemode="tozero"))
        with cols[len(panels) % 3].container(border=True):
            st.markdown("<div class='sec-title'>Typical intracellular cAMP sensor: response to cAMP</div>", unsafe_allow_html=True)
            plot(st, figg, width="stretch", key="sens_glosensor")
            st.markdown(f"<div class='note'>fold = 1 + ({P['glosensor_fold_max']:g} − 1) · c<sup>h</sup> / (c<sup>h</sup> + EC50<sup>h</sup>), "
                        f"EC50 {fmt_conc(k_glo)}, h = {P['glosensor_hill']:g} (config/assumptions.csv)</div>", unsafe_allow_html=True)

@st.cache_data(show_spinner=False, max_entries=64)
def efficacy_sweep(params, act_high, receptors_now, key, values):
    """Apparent efficacy (typical intracellular cAMP sensor signal at the high agonist concentration, % of the sensor's
    range 1x..max-fold) for each value of one parameter, all others fixed."""
    p_ = {k_: (np.asarray(v_, dtype=float) if isinstance(v_, tuple) else v_) for k_, v_ in params}
    camp_k = m.camp_sweep(np.array([act_high]), receptors_now, key, values, p=p_)[:, 0]
    return list(100 * (m.glosensor(camp_k, p_) - 1) / (p_["glosensor_fold_max"] - 1))


with tab4:
    st.markdown(f"<div class='sec-sub'>At {fmt_conc(HIGH_NM)} agonist: ConfoSeq ε<sub>tot</sub> (ε<sub>1</sub>·ε<sub>2</sub>·ε<sub>3</sub>), "
                "max GPCR activity (% of theoretical maximum) and apparent efficacy (typical intracellular cAMP sensor signal, % of the sensor's "
                "full range) as each parameter is varied over the range of its slider on the cAMP cascade tab, all other "
                "parameters at their current values (dotted line). ε<sub>tot</sub> and GPCR activity do not depend on the "
                "cascade parameters, so they are flat.</div>", unsafe_allow_html=True)
    if tab4.open:
        params_key = params_cache_key()
        cols = st.container(key="lay_sens_eff").columns(3, gap="medium")
        with st.spinner("Computing efficacy sweeps …"):
            for i, (key_, label_, unit_, vals_, now_) in enumerate(sens_panels()):
                app_s = efficacy_sweep(params_key, round(float(act_hi) / 100, 12), receptors, key_, tuple(vals_))
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=vals_, y=[e_tot_pct] * len(vals_), mode="lines", name="ConfoSeq ε<sub>tot</sub>",
                                         line=dict(color="#555", width=2, dash="dot"),
                                         hovertemplate="ε_tot: %{y:.3g} %<extra></extra>"))
                fig.add_trace(go.Scatter(x=vals_, y=[act_hi] * len(vals_), mode="lines", name="max GPCR activity",
                                         line=dict(color="#000", width=2, dash="dash"),
                                         hovertemplate="max GPCR activity: %{y:.3g} %<extra></extra>"))
                fig.add_trace(go.Scatter(x=vals_, y=app_s, mode="lines+markers", name="apparent Efficacy (cAMP sensor)",
                                         line=dict(color="#c2185b", width=2.5), marker=dict(size=5),
                                         hovertemplate="apparent efficacy: %{y:.3g} %<extra></extra>"))
                fig.add_vline(x=now_, line=dict(color="#888", dash="dot", width=1.2))
                fig.update_layout(height=300, plot_bgcolor="white", paper_bgcolor="white", font=dict(FONT, size=12),
                                  margin=dict(l=60, r=15, t=20, b=10), showlegend=True, hovermode="x unified",
                                  legend=dict(orientation="h", x=0, y=1.12, yanchor="bottom", font=dict(size=11)),
                                  xaxis=sens_xaxis(key_, label_, unit_),
                                  yaxis=dict(title="% (at high agonist)", range=[0, 105], gridcolor="#eee"))
                with cols[i % 3].container(border=True):
                    st.markdown(f"<div class='sec-title'>{label_}</div>", unsafe_allow_html=True)
                    plot(st, fig, width="stretch", key=f"senseff_{key_}")

with st.expander("Data table"):
    xs = np.logspace(lo, hi, 41)
    fs = m.distribution(xs, apo, eff, pot)
    df = pd.DataFrame(100 * fs, columns=[f"{s} (%)" for s in m.STATES])
    df.insert(0, "Agonist concentration (nM)", xs)
    df["Actual efficacy (% of theor. max)"] = 100 * m.activity(fs, a2)
    g_t, ac_t, camp_t, _ = m.camp_cascade(df["Actual efficacy (% of theor. max)"].values / 100, receptors, p=P)
    df["Active G proteins (per cell)"] = g_t
    df["G protein / AC complexes (per cell)"] = ac_t
    df["cAMP (nM)"] = camp_t
    st.dataframe(df, width="stretch", hide_index=True)
    st.download_button("Download CSV", df.to_csv(index=False), "gpcr_simulation.csv", "text/csv")

REPO = "https://github.com/Illum-Biotech/gpcr-simulation/blob/main/config/"
with st.expander("Settings and presets (editable tables)"):
    st.markdown("These tables live in the `config/` folder of the GitHub repo. Edit them there "
                "(pencil icon → change → *Commit changes*); the app updates within a minute or two.")
    for fname, title in [("settings.csv", "Axes and slider ranges"), ("assumptions.csv", "cAMP model assumptions"),
                         ("pdes.csv", "PDEs (copy numbers and kinetics)"),
                         ("camp_sliders.csv", "cAMP cascade sliders (ranges)"),
                         ("gpcrs.csv", "GPCRs"),
                         ("ligands.csv", "Ligands")]:
        st.markdown(f"**{title}** · [edit `{fname}` on GitHub]({REPO}{fname})")
        st.dataframe(pd.read_csv(m.CONFIG / fname), hide_index=True, width="stretch")

with st.expander("Model and assumptions"):
    st.markdown(m.__doc__)
    st.markdown("**cAMP cascade**\n" + m.camp_cascade.__doc__.split("\n", 2)[2].replace("    ", ""))
    d = m.camp_derived(P)
    st.markdown(
        f"With the current assumptions: Gαs {d['gs_nM']:,.0f} nM, AC {d['ac_nM']:,.1f} nM, PDE {d['pde_nM']:,.1f} nM; "
        f"maximal hydrolysis {d['vmax_nM_s']:,.0f} nM/s (cAMP half-life at low cAMP {d['half_life_s']:.1f} s); "
        f"AC turnover {d['ac_rate0']:.0f} cAMP/s per Gαs / AC complex at zero cAMP (falls as cAMP builds up); "
        f"maximal cAMP production with all AC engaged {d['pmax_nM_s']:,.0f} nM/s.")
    st.markdown("**PDEs used** (edit `config/pdes.csv`):")
    st.dataframe(pd.read_csv(m.CONFIG / "pdes.csv"), hide_index=True, width="stretch")
    st.markdown("**Source of protein copy numbers.** Gαs, adenylyl cyclase (AC3 + AC6 + AC9) and "
                "cAMP-hydrolysing PDE copy numbers per HEK293T cell are from the OpenCell protein abundance "
                "dataset (HEK293T copy numbers, nM and RNA TPM): Cho NH et al., *OpenCell: endogenous tagging for "
                "the cartography of human cellular organization*, Science 375, eabi6983 (2022); PRIDE PXD029191. "
                "Cell volume: HEK293 intracellular water space 1.21 µL per 10⁶ cells (Chien et al., Drug Metab "
                "Dispos 2016). Copy numbers are accurate to about 2-fold on average (proteomic ruler).")
