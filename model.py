"""
model.py: thermodynamic equilibrium model of a GPCR in four states S0..S3.

The receptor states form a chain of linked equilibria
    S0 <=> S1 <=> S2 <=> S3
Each step i (S_(i-1) <=> S_i) has an equilibrium position
    p_i = [S_i] / ([S_(i-1)] + [S_i])        (0..1)
and the state shares follow from the chain:
    w_0 = 1,  w_i = w_(i-1) * p_i / (1 - p_i),   fraction(S_i) = w_i / sum(w)

Without agonist (APO) the positions come from the APO distribution.

Agonist (concentrations in nM; agonist >> receptor, so free = total [A]):
  * Potency i (K_i, nM) is the observed (macroscopic) equilibrium dissociation
    constant of the agonist for step i. Occupancy: theta_i = [A] / ([A] + K_i)
  * Efficacy i (E_i) is the equilibrium position of step i in agonist-bound
    receptor: E_i of the S_(i-1)/S_i pair sits in S_i.
  * Free receptor keeps the APO position, bound receptor has position E_i, so
    at concentration [A] the step sits at the occupancy-weighted mix
        p_i([A]) = (1 - theta_i) * p_i(APO) + theta_i * E_i
    The agonist effect therefore follows receptor occupancy: it starts around
    K_i / 10, is half-developed around K_i and complete around 10 * K_i.
  * An efficacy below the APO position makes that step inverse-agonist-like.

Numerical guard: positions are kept within 1e-9 .. 1 - 1e-9 so no state share
becomes exactly 0 or infinite. A step between two empty APO states counts as
fully on the lower side.

Actual efficacy = sum_i fraction(S_i) * activity(S_i)  (% of theoretical maximum),
with activity S0 = S1 = 0, S2 = user-set (% of S3), S3 = 100 %.
"""

import numpy as np
from scipy.optimize import curve_fit

STATES = ["S0", "S1", "S2", "S3"]

# ---------------------------------------------------------------------------
# Editable tables in the config/ folder (edit them on GitHub, the app picks
# up the change on its next deploy):
#   config/settings.csv    : axis ranges and slider ranges
#   config/assumptions.csv : cAMP-cascade assumptions (G protein, AC, cAMP hydrolysis, cell volume)
#   config/gpcrs.csv    : receptor (APO) presets
#   config/ligands.csv  : ligand (agent) presets
#
# APO sliders are cascading:
#   s0  = S0 as % of all receptors
#   s1r = S1 as % of the receptors not in S0             (max 99 %)
#   s2r = S2 as % of the receptors not in S0 or S1       (max 99 %)
#   a2  = G-protein activity of S2 as % of S3            (S3 takes the rest)
# ---------------------------------------------------------------------------
from pathlib import Path
import pandas as pd

CONFIG = Path(__file__).parent / "config"
REMAINING_MAX = 99.0

CONC_MIN = CONC_MAX = POTENCY_MIN = POTENCY_MAX = ENZYME_SATURATION = None
CAMP = {}                                        # cAMP-model constants and slider ranges
APO_PRESETS, AGENT_PRESETS = {}, {}


def load_config():
    """(Re)read the three tables in config/. Called on every app run, so edits on
    GitHub take effect without restarting the app. Returns a fingerprint of the
    file contents so the app can tell when they changed."""
    global CONC_MIN, CONC_MAX, POTENCY_MIN, POTENCY_MAX, ENZYME_SATURATION, APO_PRESETS, AGENT_PRESETS, CAMP
    files = ["settings.csv", "assumptions.csv", "gpcrs.csv", "ligands.csv"]
    fingerprint = tuple((CONFIG / f).read_text(encoding="utf-8") for f in files)

    st_ = pd.read_csv(CONFIG / "settings.csv").set_index("setting")["value"].astype(float)
    CONC_MIN, CONC_MAX = st_["conc_min_nM"], st_["conc_max_nM"]
    POTENCY_MIN, POTENCY_MAX = st_["potency_min_nM"], st_["potency_max_nM"]
    ENZYME_SATURATION = st_.get("enzyme_saturation_pct", 5.0)
    ranges = dict(expression_min=1e3, expression_max=1e6, sensor_kd_min_nM=1, sensor_kd_max_nM=1e4)
    CAMP = {k: float(st_.get(k, v)) for k, v in ranges.items()}
    as_ = pd.read_csv(CONFIG / "assumptions.csv").set_index("assumption")["value"].astype(float)
    assumptions = dict(g_activation_rate_per_s=5, g_active_lifetime_s=10, ac_complex_max=5000, ac_rate_per_s=30,
                       pde_km_uM=3, camp_half_life_s=3, cell_volume_pL=2)
    CAMP.update({k: float(as_.get(k, v)) for k, v in assumptions.items()})
    CAMP["g_active_per_receptor"] = CAMP["g_activation_rate_per_s"] * CAMP["g_active_lifetime_s"]

    g = pd.read_csv(CONFIG / "gpcrs.csv").set_index("name")
    APO_PRESETS = {
        str(n).strip(): {"s0": float(r.iloc[0]), "s1r": min(float(r.iloc[1]), REMAINING_MAX),
                         "s2r": min(float(r.iloc[2]), REMAINING_MAX), "a2": float(r.iloc[3])}
        for n, r in g.iterrows()
    }
    lig = pd.read_csv(CONFIG / "ligands.csv").set_index("name")
    AGENT_PRESETS = {
        str(n).strip(): {"e1": float(r.iloc[0]), "e2": float(r.iloc[1]), "e3": float(r.iloc[2]),
                         "p1": float(r.iloc[3]), "p2": float(r.iloc[4]), "p3": float(r.iloc[5])}
        for n, r in lig.iterrows()
    }
    return hash(fingerprint)


load_config()


def apo_from_sliders(s0, s1r, s2r):
    """Cascading slider values (%) -> APO fractions of S0..S3 (sum 1)."""
    f0 = s0 / 100
    rest = 1 - f0
    f1 = rest * s1r / 100
    rest -= f1
    f2 = rest * s2r / 100
    return np.array([f0, f1, f2, rest - f2])


def enzymatic(act_pct, saturation=None):
    """Enzymatic response (% of its own maximum): linear in actual efficacy, capped at 100 %
    once actual efficacy reaches `saturation` % of the theoretical maximum."""
    saturation = ENZYME_SATURATION if saturation is None else saturation
    return np.minimum(np.asarray(act_pct) / saturation, 1.0) * 100


AVOGADRO = 6.02214076e23


def camp_cascade(activity_frac, receptors, t_end_s=600.0, dt=0.1):
    """
    cAMP cascade per cell, for an array of receptor activities (0..1, fraction of theoretical maximum).

    1. Active receptor equivalents  = receptors * activity
    2. Active G proteins (steady state) = activation rate * lifetime * active receptors
       (default 5 per second x 10 s = 50 per fully active receptor)
    3. G protein / AC complexes: every active G protein binds AC until the ceiling is reached;
       smooth saturation  C = Cmax * tanh(G / Cmax)  (slope 1 at low G, plateau at Cmax)
    4. cAMP: d[cAMP]/dt = production - Vmax*[cAMP]/(Km + [cAMP])
       production = ac_rate * C molecules/s, converted to concentration with the cell volume;
       hydrolysis is Michaelis-Menten with Km = pde_km and, at low [cAMP], half-life t1/2:
       Vmax/Km = ln2 / t1/2.  Steady state: [cAMP] = Km * P / (Vmax - P).
       (If production exceeds Vmax there is no steady state; [cAMP] is then shown after 10 min.)
    Returns (G_active, AC_complexes, cAMP_nM), each an array like activity_frac.
    """
    c = CAMP
    a = np.clip(np.asarray(activity_frac, dtype=float), 0, 1)
    g = c["g_active_per_receptor"] * receptors * a
    cplx = c["ac_complex_max"] * np.tanh(g / c["ac_complex_max"])
    nM_per_molecule = 1e9 / (AVOGADRO * c["cell_volume_pL"] * 1e-12)
    prod = c["ac_rate_per_s"] * cplx * nM_per_molecule          # nM/s
    km = c["pde_km_uM"] * 1000.0                                  # nM
    k = np.log(2) / c["camp_half_life_s"]
    vmax = k * km                                                 # nM/s
    with np.errstate(divide="ignore", invalid="ignore"):
        camp = np.where(prod < vmax, km * prod / (vmax - prod), np.nan)
    if np.isnan(camp).any():                                      # no steady state: integrate to t_end
        c_t = np.zeros_like(prod)
        for _ in range(int(round(t_end_s / dt))):
            c_t = (c_t + dt * prod) / (1 + dt * vmax / (km + c_t))
        camp = np.where(np.isnan(camp), c_t, camp)
    return g, cplx, camp


def sensor_response(camp_nM, kd_nM):
    """Fraction of cAMP sensor occupied (%), simple 1:1 binding."""
    return 100 * camp_nM / (camp_nM + kd_nM)


def ec50(x, y):
    """Concentration where y is halfway between its lowest and highest value (log interpolation)."""
    y = np.asarray(y)
    if np.ptp(y) < 1e-6:
        return None
    # a bell-shaped (biphasic) curve has no single EC50
    span = np.ptp(y)
    if (y.max() - max(y[0], y[-1]) > 0.05 * span) or (min(y[0], y[-1]) - y.min() > 0.05 * span):
        return None
    rising = y[-1] >= y[0]
    half = (y.min() + y.max()) / 2
    idx = np.argmax(y >= half) if rising else np.argmax(y <= half)
    if idx == 0:
        return float(x[0])
    x0, x1, y0, y1 = np.log10(x[idx - 1]), np.log10(x[idx]), y[idx - 1], y[idx]
    return float(10 ** (x0 + (half - y0) * (x1 - x0) / (y1 - y0)))


P_EPS = 1e-9


def distribution(conc, apo, eff, pot):
    """
    conc: scalar or array of agonist concentrations (nM)
    apo:  4 fractions (sum 1) for S0..S3 without agonist
    eff:  3 efficacies (0..1), position of each step in agonist-bound receptor
    pot:  3 potencies K_i (nM), observed dissociation constants
    Returns array of shape (len(conc), 4) with equilibrium state fractions.
    """
    c = np.atleast_1d(np.asarray(conc, dtype=float))
    apo = np.asarray(apo, dtype=float)
    pair = apo[:-1] + apo[1:]
    p_apo = np.where(pair > 0, apo[1:] / np.where(pair > 0, pair, 1), 0.0)
    eff = np.asarray(eff, dtype=float)
    theta = c[:, None] / (c[:, None] + np.asarray(pot, dtype=float)[None, :])
    p = (1 - theta) * p_apo[None, :] + theta * eff[None, :]
    p = np.clip(p, P_EPS, 1 - P_EPS)
    logw = np.concatenate([np.zeros((c.size, 1)), np.cumsum(np.log(p / (1 - p)), axis=1)], axis=1)
    logw -= logw.max(axis=1, keepdims=True)
    w = np.exp(logw)
    return w / w.sum(axis=1, keepdims=True)


def activity(fractions, a2):
    """Signalling activity (0..1) from state fractions; a2 = activity of S2 (0..1)."""
    weights = np.array([0.0, 0.0, a2, 1.0])
    return fractions @ weights


def hill(x, bottom, top, ec50, n):
    return bottom + (top - bottom) / (1.0 + (ec50 / x) ** n)


def fit_hill(x, y):
    """4-parameter logistic fit. Returns (bottom, top, ec50, n) or None."""
    if np.ptp(y) < 1e-6:
        return None
    try:
        p0 = [y[0], y[-1], float(np.sqrt(x[0] * x[-1])), 1.0]
        bounds = ([-50, -50, x[0] / 100, 0.05], [150, 150, x[-1] * 100, 10])
        popt, _ = curve_fit(hill, x, y, p0=p0, bounds=bounds, maxfev=20000)
        return popt
    except Exception:
        return None
