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
    files = ["settings.csv", "assumptions.csv", "pdes.csv", "gpcrs.csv", "ligands.csv", "camp_sliders.csv"]
    fingerprint = tuple((CONFIG / f).read_text(encoding="utf-8") for f in files)

    st_ = pd.read_csv(CONFIG / "settings.csv").set_index("setting")["value"].astype(float)
    CONC_MIN, CONC_MAX = st_["conc_min_nM"], st_["conc_max_nM"]
    POTENCY_MIN, POTENCY_MAX = st_["potency_min_nM"], st_["potency_max_nM"]
    ENZYME_SATURATION = st_.get("enzyme_saturation_pct", 5.0)
    ranges = dict(expression_min=1e3, expression_max=1e6, camp_range_min_nM=100, camp_range_max_nM=1e5,
                  camp_range_width_decades=2, expression_start=1e5, camp_range_start_nM=100,
                  high_agonist_nM=1e4, glosensor_ec50_min_uM=0.1, glosensor_ec50_max_uM=100)
    CAMP = {k: float(st_.get(k, v)) for k, v in ranges.items()}
    as_ = pd.read_csv(CONFIG / "assumptions.csv").set_index("assumption")["value"].astype(float)
    assumptions = dict(g_activation_rate_per_s=5, g_active_lifetime_s=10, gs_copies_per_cell=350000,
                       ac_copies_per_cell=15000, gas_ac_kd_nM=200, ac_kcat_per_s=10, ac_km_atp_uM=315, ac_ki_camp_uM=1000,
                       atp_uM=5000, cell_volume_pL=1.21, incubation_time_min=5,
                       glosensor_ec50_uM=9.0, glosensor_fold_max=500, glosensor_hill=1.0,
                       camp_effect_threshold_uM=10.0, protein_per_cell_pg=265.0)
    CAMP.update({k: float(as_.get(k, v)) for k, v in assumptions.items()})
    CAMP["g_active_per_receptor"] = CAMP["g_activation_rate_per_s"] * CAMP["g_active_lifetime_s"]
    PDES = pd.read_csv(CONFIG / "pdes.csv")
    CAMP["pde_names"] = PDES["pde"].astype(str).tolist()
    CAMP["pde_copies"] = PDES["copies_per_cell"].astype(float).values
    CAMP["pde_kcat"] = PDES["kcat_per_s"].astype(float).values
    CAMP["pde_km_nM"] = PDES["km_uM"].astype(float).values * 1000.0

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


def camp_cascade(activity_frac, receptors, t_end_s=None, dt=0.25, p=None):
    """
    cAMP cascade per cell, for an array of receptor activities (0..1, fraction of theoretical maximum).
    Protein copy numbers (Gαs, AC, PDEs) are HEK293T values from the OpenCell protein abundance
    dataset (Cho et al., Science 2022; PRIDE PXD029191). Values: config/assumptions.csv, config/pdes.csv.

    1. Active receptor equivalents R* = receptors * activity
    2. Active Gαs at steady state, limited by the Gαs pool (Gs_tot):
       G* = Gs_tot * y / (1 + y),  y = rate * lifetime * R* / Gs_tot
       (50 active Gαs per fully active receptor while Gαs is plentiful)
    3. Gαs / AC complexes by mass-action binding (Kd = gas_ac_kd_nM), exact quadratic solution
       that accounts for depletion of both partners (all in nM):
           C = ((G* + AC + Kd) - sqrt((G* + AC + Kd)^2 - 4 G* AC)) / 2
    4. cAMP production P = ac_rate([cAMP]) * C (molecules/s, converted to nM with the cell volume).
       The turnover per Gαs / AC complex follows Michaelis-Menten kinetics for ATP, with cAMP
       (the product already present) as a competitive inhibitor:
           ac_rate = kcat * [ATP] / (Km_ATP * (1 + [cAMP] / Ki_cAMP) + [ATP])
    5. cAMP hydrolysis: sum over the PDEs detected in HEK293T, each with its own copy number,
       kcat and Km (Michaelis-Menten):  H([cAMP]) = sum_j kcat_j [PDE_j] [cAMP] / (Km_j + [cAMP])
       High-affinity PDEs (PDE3B, PDE7A, PDE10A) saturate first; at high cAMP the hydrolysis
       capacity is limited to sum_j kcat_j [PDE_j].
    6. [cAMP] is integrated from 0 over the incubation time (5 min, assumptions.csv).
       Where production stays below the PDE capacity this
       reaches the steady state P = H([cAMP]) within seconds. Where production exceeds (or nearly
       equals) the total PDE capacity there is no steady state within the incubation: cAMP keeps rising;
       these points are flagged.
    Returns (G_active, AC_complexes, cAMP_nM, steady) - arrays like activity_frac;
    steady is False where no steady state exists.
    """
    c = CAMP if p is None else p
    t_end_s = c["incubation_time_min"] * 60 if t_end_s is None else t_end_s
    a = np.clip(np.atleast_1d(np.asarray(activity_frac, dtype=float)), 0, 1)
    gs_tot, ac_tot = c["gs_copies_per_cell"], c["ac_copies_per_cell"]
    y = c["g_active_per_receptor"] * receptors * a / gs_tot
    g = gs_tot * y / (1 + y)
    npm = nm_per_molecule(c)
    gn, an, kd = g * npm, ac_tot * npm, c["gas_ac_kd_nM"]
    b = gn + an + kd
    cplx = (b - np.sqrt(np.maximum(b * b - 4 * gn * an, 0.0))) / 2 / npm   # complexes per cell
    prod_max = cplx * npm                                        # nM complexes; times ac_rate gives nM/s
    vmax = c["pde_kcat"] * c["pde_copies"] * npm                 # nM/s per PDE
    km = c["pde_km_nM"]

    def hydrolysis(x):                                           # x: array of cAMP (nM)
        return (vmax[None, :] * x[:, None] / (km[None, :] + x[:, None])).sum(axis=1)

    # Integrate from [cAMP] = 0 over t_end (semi-implicit Euler, stable for fast hydrolysis).
    # Where a steady state exists and is reached within t_end this equals the steady state.
    c_t = np.zeros_like(prod_max)
    for _ in range(int(round(t_end_s / dt))):
        prod_t = ac_rate(c_t, c) * prod_max
        c_t = (c_t + dt * prod_t) / (1 + dt * (vmax[None, :] / (km[None, :] + c_t[:, None])).sum(axis=1))
    camp = c_t
    prod = ac_rate(camp, c) * prod_max
    # steady state reached? (net rate negligible compared with production)
    steady = np.abs(prod - hydrolysis(camp)) <= 0.01 * np.maximum(prod, 1e-12)
    return g, cplx, camp, steady


def camp_sweep(activity_frac, receptors, key, values, dt=0.25, p=None):
    """
    cAMP after the incubation for every agonist concentration (activity_frac, length n) and every
    value of one parameter (key, k values), all other parameters as in p. key is a name in p
    (e.g. "ac_kcat_per_s"), "receptors" or "incubation_time_min". Same model as camp_cascade,
    vectorised over the parameter values. Returns an array of shape (k, n), cAMP in nM.
    """
    c = dict(CAMP if p is None else p)
    a1 = np.clip(np.asarray(activity_frac, dtype=float), 0, 1)
    vals = np.asarray(values, dtype=float)
    k, n = len(vals), len(a1)
    a = np.tile(a1, k)
    col = np.repeat(vals, n)
    if key == "receptors":
        receptors = col
    elif key != "incubation_time_min":
        c[key] = col
    c["g_active_per_receptor"] = c["g_activation_rate_per_s"] * c["g_active_lifetime_s"]
    gs_tot, ac_tot = c["gs_copies_per_cell"], c["ac_copies_per_cell"]
    y = c["g_active_per_receptor"] * receptors * a / gs_tot
    g = gs_tot * y / (1 + y)
    npm = nm_per_molecule(c)
    gn, an, kd = g * npm, ac_tot * npm, c["gas_ac_kd_nM"]
    b = gn + an + kd
    prod_max = (b - np.sqrt(np.maximum(b * b - 4 * gn * an, 0.0))) / 2      # complexes, nM
    vmax = c["pde_kcat"] * c["pde_copies"] * npm
    km = c["pde_km_nM"]
    if key == "incubation_time_min":
        t_steps = np.rint(vals * 60 / dt).astype(int)
        out = np.zeros((k, n))
    else:
        t_steps = np.array([int(round(c["incubation_time_min"] * 60 / dt))])
    c_t = np.zeros_like(prod_max)
    for step in range(1, int(t_steps.max()) + 1):
        c_t = (c_t + dt * ac_rate(c_t, c) * prod_max) / (1 + dt * (vmax[None, :] / (km[None, :] + c_t[:, None])).sum(axis=1))
        if key == "incubation_time_min":
            for i in np.nonzero(t_steps == step)[0]:
                out[i] = c_t.reshape(k, n)[i]
    return out if key == "incubation_time_min" else c_t.reshape(k, n)


def nm_per_molecule(p=None):
    return 1e9 / (AVOGADRO * (CAMP if p is None else p)["cell_volume_pL"] * 1e-12)


def ac_rate(camp_nM, p=None):
    """cAMP made per Gαs / AC complex per second at the given cAMP (nM): MM in ATP, cAMP competitive."""
    c = CAMP if p is None else p
    return c["ac_kcat_per_s"] * c["atp_uM"] / (
        c["ac_km_atp_uM"] * (1 + np.asarray(camp_nM, dtype=float) / (1000 * c["ac_ki_camp_uM"])) + c["atp_uM"])


def camp_derived(p=None):
    """Derived numbers shown in the documentation."""
    c = CAMP if p is None else p
    npm = nm_per_molecule(c)
    vmax = c["pde_kcat"] * c["pde_copies"] * npm
    k_low = (vmax / c["pde_km_nM"]).sum()                        # first-order rate at low cAMP (1/s)
    return dict(gs_nM=c["gs_copies_per_cell"] * npm, ac_nM=c["ac_copies_per_cell"] * npm,
                pde_nM=c["pde_copies"].sum() * npm, vmax_nM_s=vmax.sum(),
                half_life_s=np.log(2) / k_low,
                pmax_nM_s=float(ac_rate(0.0, c)) * c["ac_copies_per_cell"] * npm,
                ac_rate0=float(ac_rate(0.0, c)))


def glosensor(camp_nM, p=None):
    """
    GloSensor-22F luminescence as fold over basal (no cAMP) for a cAMP concentration (nM):
        fold = 1 + (F - 1) * c^h / (c^h + EC50^h)
    F = glosensor_fold_max, EC50 = glosensor_ec50_uM, h = glosensor_hill (config/assumptions.csv).
    """
    c_ = CAMP if p is None else p
    c = np.maximum(np.asarray(camp_nM, dtype=float), 0.0)
    h, k = c_["glosensor_hill"], 1000 * c_["glosensor_ec50_uM"]
    return 1 + (c_["glosensor_fold_max"] - 1) * c ** h / (c ** h + k ** h)


def sensor_response(camp_nM, low_nM, high_nM):
    """
    (Not used in the app at the moment.) cAMP assay response (%) as an S-shaped curve in log[cAMP] across the sensor's dynamic range.
    Inputs: cAMP concentration, lower and upper end of the dynamic range (nM).
    Position in the range on a log scale, clipped to 0–1:
        x = (log[cAMP] − log low) / (log high − log low)
    Smooth step (sigmoidal, flat at both ends, 50 % at the geometric mean of the two ends):
        response = 100 · (3x² − 2x³)
    So the response is exactly 0 % at or below the lower end and exactly 100 % at or above the upper end.
    """
    camp = np.maximum(np.asarray(camp_nM, dtype=float), 1e-12)
    x = np.clip((np.log10(camp) - np.log10(low_nM)) / (np.log10(high_nM) - np.log10(low_nM)), 0.0, 1.0)
    return 100 * x * x * (3 - 2 * x)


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
    eff:  3 efficacies (0..1). Sequential: efficacy i is the share of receptors that have reached
          S_(i-1) and move on to S_i. At saturating agonist, 50/50/50 % gives S0 50, S1 25, S2 12.5,
          S3 12.5 %; S3 = efficacy 1 x 2 x 3 (total efficacy).
    pot:  3 potencies K_i (nM): concentration at which step i is half-way from APO to agonist-bound
    Returns array of shape (len(conc), 4) with equilibrium state fractions.
    """
    c = np.atleast_1d(np.asarray(conc, dtype=float))
    apo = np.asarray(apo, dtype=float)
    # APO as the same sequence: q_i = share of receptors at or beyond S_(i-1) that are at or beyond S_i
    tail = np.cumsum(apo[::-1])[::-1]                      # fraction in S_i or higher, i = 0..3
    q_apo = np.where(tail[:-1] > 0, tail[1:] / np.where(tail[:-1] > 0, tail[:-1], 1), 0.0)
    eff = np.asarray(eff, dtype=float)
    theta = c[:, None] / (c[:, None] + np.asarray(pot, dtype=float)[None, :])
    q = np.clip((1 - theta) * q_apo[None, :] + theta * eff[None, :], 0.0, 1.0)
    reach = np.concatenate([np.ones((c.size, 1)), np.cumprod(q, axis=1)], axis=1)   # reached S_i or beyond
    return reach - np.concatenate([reach[:, 1:], np.zeros((c.size, 1))], axis=1)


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
