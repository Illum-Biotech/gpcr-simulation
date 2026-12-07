"""
model.py: thermodynamic equilibrium model of a GPCR in four states S0..S3.

The receptor states form a chain of linked equilibria
    S0 <=> S1 <=> S2 <=> S3
with one equilibrium constant per step, L_i = [S_i] / [S_(i-1)].
At equilibrium every state's share is fixed by these constants:
    w_0 = 1,  w_i = L_1 * ... * L_i,   fraction(S_i) = w_i / (w_0 + ... + w_3)

Without agonist (APO), the constants come from the APO state distribution:
    L_i(apo) = APO(S_i) / APO(S_(i-1))

Agonist (all concentrations in nM; agonist >> receptor, so free = total [A]):
  * Potency i (K_i, nM) is the agonist dissociation constant governing step i.
    Fraction of receptor bound for that step: theta_i = [A] / ([A] + K_i)
  * Efficacy i (E_i) is the position of step i when agonist is bound:
    in agonist-bound receptor, E_i of the S_(i-1)/S_i pair sits in S_i,
    so L_i(bound) = E_i / (1 - E_i).
  * The equilibrium constant at concentration [A] is the binding-weighted mix
    (the classic two-state / ternary-complex form, applied step by step):
        L_i([A]) = (L_i(apo) + L_i(bound) * [A]/K_i) / (1 + [A]/K_i)
  * An efficacy below the APO position makes that step inverse-agonist-like.

Numerical guards: APO equilibrium constants are kept within 1e-3 .. 1e3
(an APO state set to 0 % is treated as 1000x disfavoured), and efficacies are
kept within 0.1 .. 99.9 %, so no constant becomes exactly 0 or infinite.

Note: as in the classic ternary-complex model, K_i is the agonist's affinity
for the lower state of step i. A high-efficacy agonist therefore produces its
effect at concentrations well BELOW K_i when the upper state is rare in APO
(the apparent EC50 shifts left). The chart range adapts to show this.

Signalling activity = sum_i fraction(S_i) * activity(S_i),
with activity S0 = S1 = 0, S2 = user-set, S3 = 100 %.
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
    rising = y[-1] >= y[0]
    half = (y.min() + y.max()) / 2
    idx = np.argmax(y >= half) if rising else np.argmax(y <= half)
    if idx == 0:
        return float(x[0])
    x0, x1, y0, y1 = np.log10(x[idx - 1]), np.log10(x[idx]), y[idx - 1], y[idx]
    return float(10 ** (x0 + (half - y0) * (x1 - x0) / (y1 - y0)))


POTENCY_MIN, POTENCY_MAX = 0.01, 10_000.0    # nM
CONC_MIN, CONC_MAX = 1e-10, 1e8              # widest concentration range considered (nM)
L_MIN, L_MAX = 1e-3, 1e3
EFF_MIN, EFF_MAX = 0.001, 0.999


def distribution(conc, apo, eff, pot):
    """
    conc: scalar or array of agonist concentrations (nM)
    apo:  4 fractions (sum 1) for S0..S3 without agonist
    eff:  3 efficacies (0..1)
    pot:  3 potencies K_i (nM)
    Returns array of shape (len(conc), 4) with equilibrium state fractions.
    """
    c = np.atleast_1d(np.asarray(conc, dtype=float))
    apo = np.asarray(apo, dtype=float)
    eff = np.clip(np.asarray(eff, dtype=float), EFF_MIN, EFF_MAX)
    with np.errstate(divide="ignore", invalid="ignore"):
        L_apo = np.where(apo[:-1] > 0, apo[1:] / np.where(apo[:-1] > 0, apo[:-1], 1), L_MAX)
    L_apo = np.where((apo[1:] == 0), L_MIN, L_apo)          # empty APO state -> strongly disfavoured
    L_apo = np.clip(L_apo, L_MIN, L_MAX)
    L_bound = eff / (1 - eff)
    r = c[:, None] / np.asarray(pot, dtype=float)[None, :]          # [A]/K_i
    L = (L_apo[None, :] + L_bound[None, :] * r) / (1 + r)             # shape (n, 3)
    logw = np.concatenate([np.zeros((c.size, 1)), np.cumsum(np.log(L), axis=1)], axis=1)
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
