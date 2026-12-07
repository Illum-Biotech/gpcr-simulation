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

# APO box. Sliders are cascading:
#   s0  = S0 as % of all receptors
#   s1r = S1 as % of the receptors not in S0
#   s2r = S2 as % of the receptors not in S0 or S1   (S3 takes the rest)
#   a2  = G-protein activity of S2 as % of S3
APO_DEFAULTS = {"s0": 95.0, "s1r": 99.0, "s2r": 99.0, "a2": 50.0}

APO_PRESETS = {
    "No intrinsic activity":     {"s0": 95.0, "s1r": 99.0, "s2r": 99.0},
    "Medium intrinsic activity": {"s0": 60.0, "s1r": 50.0, "s2r": 50.0},
    "High intrinsic activity":   {"s0": 30.0, "s1r": 50.0, "s2r": 50.0},
}

# Agent box. Efficacies in %, potencies in nM (K1 < K2 < K3).
AGENT_DEFAULTS = {"e1": 100.0, "e2": 80.0, "e3": 60.0, "p1": 0.1, "p2": 10.0, "p3": 1000.0}

AGENT_PRESETS = {
    "Full agonist": {},
    "Partial agonist": {"e1": 80.0, "e2": 40.0, "e3": 20.0},
    "Stops at S2": {"e3": 0.0},
    "Low potency": {"p1": 10.0, "p2": 300.0, "p3": 5000.0},
}

# Enzymatic read-out (e.g. cAMP) saturates when actual efficacy reaches this % of the theoretical maximum
ENZYME_SATURATION = 5.0


def apo_from_sliders(s0, s1r, s2r):
    """Cascading slider values (%) -> APO fractions of S0..S3 (sum 1)."""
    f0 = s0 / 100
    rest = 1 - f0
    f1 = rest * s1r / 100
    rest -= f1
    f2 = rest * s2r / 100
    return np.array([f0, f1, f2, rest - f2])


def enzymatic(act_pct, saturation=ENZYME_SATURATION):
    """Enzymatic response (% of its own maximum): linear in actual efficacy, capped at 100 %
    once actual efficacy reaches `saturation` % of the theoretical maximum."""
    return np.minimum(np.asarray(act_pct) / saturation, 1.0) * 100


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


POTENCY_MIN, POTENCY_MAX = 0.01, 10_000.0    # nM
CONC_MIN, CONC_MAX = 1e-10, 1e8              # widest concentration range considered (nM)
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


def auto_range(apo, eff, pot, pad=1.5):
    """Concentration range (log10 nM) where the state distribution actually changes."""
    x = np.logspace(np.log10(CONC_MIN), np.log10(CONC_MAX), 1000)
    f = distribution(x, apo, eff, pot)
    change = np.abs(f - f[0]).sum(axis=1)
    total = change[-1] if change[-1] > 1e-9 else change.max()
    lx = np.log10(x)
    if total < 1e-9:
        lo, hi = np.log10(pot[0]) - 2, np.log10(pot[-1]) + 2
    else:
        lo = lx[np.argmax(change >= 0.005 * total)]
        hi = lx[np.argmax(change >= 0.995 * total)]
    lo, hi = min(lo, np.log10(pot[0])) - pad, max(hi, np.log10(pot[-1])) + pad
    return max(lo, lx[0]), min(hi, lx[-1])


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
