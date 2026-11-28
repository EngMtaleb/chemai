"""Project 8, phase 2: the DFT-based microkinetic model of Campos et al. on the reactor data.

Model: B. Lacerda de Oliveira Campos et al., React. Chem. Eng. 6 (2021) 868 (open access), with
the published correction (React. Chem. Eng. 6 (2021) 1483): 25 reversible steps on three kinds
of site, (a) Cu(211), (b) Cu/Zn(211), (c) hydrogen and water. Every number in STEPS is copied
from Table 2 of the paper; nothing in this file is fitted to the data of this repository.

    rate_k = T^(1+b) kB/h exp(dS/R - E/RT) * prod(f_gas / 1 bar) * prod(site_share * coverage)

    python micro.py MODEL_TABLE_CSV OUT_DIR
"""
import sys

import time

import numpy as np
import pandas as pd
from scipy.integrate import solve_ivp
from scipy.optimize import root

import classic

VERSION = "2026-11-17c"
MAX_SOLVE_CALLS = 500_000          # a normal surface needs 5 000 to 40 000
MAX_SOLVE_SECONDS = 900.0
R = 8.31446e-3                       # kJ/mol/K, the value printed in the paper
KB_H = 1.38065e-23 / 6.62607e-34     # 1/(K s)
N_SITES = 2.00                       # mol of active sites per kg of catalyst, fitted by the authors
RWGS_SHIFT = 15.44                   # kJ/mol on R24 and R25 when the feed CO2/COx exceeds 0.65
GAS = ["h2", "co", "co2", "meoh", "h2o"]

# No, forward side, reverse side, dS+ (J/mol/K), E+ (kJ/mol), beta+, dS-, E-, beta-
STEPS = [
    (1, "h2 2*c", "2H_c", -119.24, 69.57, 0.000, 1.72, 93.01, 0.000),
    (2, "co *a", "CO_a", -158.23, 0.00, 0.000, 0.00, 58.37, 0.000),
    (3, "co *b", "CO_b", -151.60, 8.90, -0.119, -6.64, 0.00, 0.119),
    (4, "co2 *a", "CO2_a", -144.74, 0.00, -0.129, -7.22, 52.29, 0.129),
    (5, "co2 *b", "CO2_b", -138.11, 0.00, -0.249, -13.86, 51.59, 0.249),
    (6, "H3CO_a H_c", "meoh *a *c", 56.99, 81.22, -0.547, -181.26, 32.93, 0.547),
    (7, "H3CO_b H_c", "meoh *b *c", 47.03, 92.56, -0.368, -171.30, 23.61, 0.368),
    (8, "h2o *c", "H2O_c", -177.19, 0.00, 0.378, 21.08, 31.21, -0.378),
    (9, "H2O_c *c", "OH_c H_c", 5.99, 79.84, 0.140, 21.60, 105.17, -0.140),
    (10, "CO_a H_c", "HCO_a *c", 25.38, 84.62, -0.299, -21.90, 20.55, 0.299),
    (11, "HCO_a H_c", "H2CO_a *c", 15.73, 56.26, -0.299, -8.10, 92.81, 0.299),
    (12, "CO2_a H_c", "HCOO_a *c", 36.44, 77.74, -0.249, 8.72, 109.64, 0.249),
    (13, "CO2_b H_c", "HCOO_b *c", 43.07, 60.24, -0.368, 2.08, 105.43, 0.368),
    (14, "HCOO_a H_c", "HCOOH_a *c", 10.42, 128.23, 0.000, -153.70, 29.81, 0.000),
    (15, "HCOO_b H_c", "HCOOH_b *c", 10.42, 136.53, 0.000, -153.70, 7.72, 0.000),
    (16, "HCOOH_a H_c", "H2COOH_a *c", -150.42, 46.89, 0.000, -25.96, 62.43, 0.000),
    (17, "HCOOH_b H_c", "H2COOH_b *c", -150.42, 1.54, 0.000, -25.96, 48.92, 0.000),
    (18, "H2COOH_a *c", "H2CO_a OH_c", -20.59, 20.52, -0.249, -15.21, 38.77, 0.249),
    (19, "H2COOH_b *c", "H2CO_b OH_c", -13.95, 11.22, -0.368, -21.85, 9.96, 0.368),
    (20, "H2CO_a H_c", "H3CO_a *c", 42.42, 52.66, -0.547, -13.47, 107.12, 0.547),
    (21, "H2CO_b H_c", "H3CO_b *c", 32.46, 51.46, -0.368, -3.51, 132.06, 0.368),
    (22, "CO_a OH_c", "COOH_a *c", -11.31, 79.90, -0.119, -3.74, 16.05, 0.119),
    (23, "CO_b OH_c", "COOH_b *c", -11.31, 13.33, -0.119, -3.74, 16.05, 0.119),
    (24, "COOH_a OH_c", "CO2_a H2O_c", 9.92, 17.09, -0.119, -22.36, 60.82, 0.119),
    (25, "COOH_b OH_c", "CO2_b H2O_c", 9.92, 17.09, -0.119, -22.37, 60.82, 0.119),
]

# Global routes as sums of steps, used only to check the copied table against the gas-phase
# thermodynamics the authors imposed (their eqns 21-27 and Table S2 of the supplement).
ROUTES = {
    "CO + 2 H2 = CH3OH, site a": {2: 1, 1: 2, 10: 1, 11: 1, 20: 1, 6: 1},
    "CO2 + 3 H2 = CH3OH + H2O, site a": {4: 1, 1: 3, 12: 1, 14: 1, 16: 1, 18: 1, 20: 1, 6: 1, 9: -1, 8: -1},
    "CO2 + 3 H2 = CH3OH + H2O, site b": {5: 1, 1: 3, 13: 1, 15: 1, 17: 1, 19: 1, 21: 1, 7: 1, 9: -1, 8: -1},
    "CO + H2O = CO2 + H2, site a": {2: 1, 8: 1, 9: 2, 22: 1, 24: 1, 4: -1, 1: -1},
    "CO + H2O = CO2 + H2, site b": {3: 1, 8: 1, 9: 2, 23: 1, 25: 1, 5: -1, 1: -1},
}
# Table S2 of the supplement: dG = A1 + A2 T + A3 T ln T (kJ/mol), per global reaction
GIBBS = {"CO + 2 H2 = CH3OH": (-83.913, 34.924e-3, 28.138e-3),
         "CO2 + 3 H2 = CH3OH + H2O": (-39.541, -69.587e-3, 37.259e-3),
         "CO + H2O = CO2 + H2": (-44.378, 104.505e-3, -9.118e-3)}


def _side(text):
    out = {}
    for tok in text.split():
        n = 1
        if tok[0].isdigit():
            n, tok = int(tok[0]), tok[1:]
        out[tok] = out.get(tok, 0) + n
    return out


def _species():
    names = []
    for s in STEPS:
        for side in (s[1], s[2]):
            for k in _side(side):
                if k not in GAS and k not in names:
                    names.append(k)
    return names


SURF = _species()                                    # 23 surface species including free sites
SITE = np.array(["abc".index(n[-1]) for n in SURF])  # 0 = a, 1 = b, 2 = c
N_S, N_R = len(SURF), len(STEPS)


def _matrices():
    gf, gr = np.zeros((N_R, len(GAS))), np.zeros((N_R, len(GAS)))
    sf, sr = np.zeros((N_R, N_S)), np.zeros((N_R, N_S))
    for k, s in enumerate(STEPS):
        for side, g, m in ((s[1], gf, sf), (s[2], gr, sr)):
            for name, n in _side(side).items():
                if name in GAS:
                    g[k, GAS.index(name)] = n
                else:
                    m[k, SURF.index(name)] = n
    return gf, gr, sf, sr


GF, GR, SF, SR = _matrices()
NU_S = (SR - SF).T                                   # surface species x steps
NU_G = (GR - GF).T                                   # gas species x steps
ABS_NU = np.abs(NU_S)
FREE = np.array([SURF.index("*" + s) for s in "abc"])
PAR = np.array([s[3:] for s in STEPS], float)        # dS+, E+, b+, dS-, E-, b-


def parameters(rwgs=False, shift=None, species=None):
    """Copy of the table with optional energy errors, in kJ/mol.

    shift:   {step number: d} moves the transition state of that step (both barriers by d).
    species: {surface species: d} makes that adsorbed species less stable by d; barriers of the
             steps that consume it fall by d. Gas-phase thermodynamics stay untouched in both cases.
    """
    p = PAR.copy()
    if rwgs:
        for no in (24, 25):
            p[no - 1, [1, 4]] += RWGS_SHIFT
    for no, d in (shift or {}).items():
        p[no - 1, [1, 4]] += d
    if species:
        d = np.zeros(N_S)
        for name, v in species.items():
            d[SURF.index(name)] = v
        p[:, 1] -= SF @ d
        p[:, 4] -= SR @ d
    return p


def ln_k(t, p):
    """Natural log of the forward and reverse rate constants at temperature t (K)."""
    lt = np.log(t)
    f = (1 + p[:, 2]) * lt + np.log(KB_H) + p[:, 0] * 1e-3 / R - p[:, 1] / (R * t)
    r = (1 + p[:, 5]) * lt + np.log(KB_H) + p[:, 3] * 1e-3 / R - p[:, 4] / (R * t)
    return f, r


def zinc_coverage(co2_share):
    """Constant coverage chosen by the feed, as in the published correction (its Table 5)."""
    if co2_share < 0.001:
        return 0.90
    return 0.50 if co2_share <= 0.90 else 0.10


class Surface:
    """Steady state of the 23 surface species at one gas composition."""

    def __init__(self, t, fug, phi, par, crowd=None):
        self.t, self.phi = t, phi
        # crowd: {species: eps in kJ/mol}. The species becomes less stable by eps * (its own coverage);
        # barriers of the steps that consume it fall by the same amount, transition states stay.
        self.crowd = [(SURF.index(n), e / (R * t)) for n, e in (crowd or {}).items() if e]
        self.lkf, self.lkr = ln_k(t, par)
        lf = np.log(np.array([max(fug[g], 1e-12) for g in GAS]))
        self.cf = self.lkf + GF @ lf
        self.cr = self.lkr + GR @ lf
        # phi: the Cu/Zn share (Cu takes the rest), or a pair (Cu share, Cu/Zn share) when some sites are blocked
        a_share, b_share = phi if isinstance(phi, tuple) else (1 - phi, phi)
        self.lshare = np.log(np.array([a_share, b_share, 1.0]))[SITE]

    def rates(self, theta):
        x = np.log(np.maximum(theta, 1e-300)) + self.lshare
        lf, lr = self.cf + SF @ x, self.cr + SR @ x
        for i, e in self.crowd:
            lf, lr = lf + SF[:, i] * e * theta[i], lr + SR[:, i] * e * theta[i]
        return np.exp(lf), np.exp(lr)

    def _orders(self, theta):
        """d ln(rate) / d ln(coverage) for forward and reverse directions."""
        if not self.crowd:
            return SF, SR
        of, orr = SF.copy(), SR.copy()
        for i, e in self.crowd:
            of[:, i] += SF[:, i] * e * theta[i]
            orr[:, i] += SR[:, i] * e * theta[i]
        return of, orr

    def rhs(self, _, theta):
        rf, rr = self.rates(theta)
        return NU_S @ (rf - rr)

    def jac(self, _, theta):
        rf, rr = self.rates(theta)
        of, orr = self._orders(theta)
        return NU_S @ (rf[:, None] * of - rr[:, None] * orr) / np.maximum(theta, 1e-300)

    def _newton(self, theta, tol=1e-10, max_iter=80):
        """Damped Newton on ln(coverage). Each species row is scaled by its own turnover."""
        x = np.log(np.clip(theta, 1e-80, 1.0))
        for _ in range(max_iter):
            th = np.exp(x)
            rf, rr = self.rates(th)
            turn = ABS_NU @ (rf + rr) + 1e-300
            f = NU_S @ (rf - rr) / turn
            of, orr = self._orders(th)
            j = NU_S @ (rf[:, None] * of - rr[:, None] * orr) / turn[:, None]
            for s in range(3):                          # one balance replaces each free-site row
                f[FREE[s]] = th[SITE == s].sum() - 1.0
                j[FREE[s]] = np.where(SITE == s, th, 0.0)
            if np.max(np.abs(f)) < tol:
                return th
            try:
                dx = np.linalg.solve(j, -f)
            except np.linalg.LinAlgError:
                return None
            if not np.all(np.isfinite(dx)):
                return None
            x = np.minimum(x + dx * min(1.0, 2.0 / np.max(np.abs(dx))), 0.0)
        return None

    def solve(self, start=None):
        """Newton from `start` if given; otherwise (or on failure) integrate from an empty surface."""
        if start is not None:
            th = self._newton(start)
            if th is not None:
                return th
        th0 = np.full(N_S, 1e-12)
        th0[FREE] = 1.0
        t_start, calls = time.time(), [0]

        def guarded(t, y):                                         # a surface that never settles must not hang the caller
            calls[0] += 1                                          # counted, so the same surfaces are given up on any machine
            if calls[0] > MAX_SOLVE_CALLS or (calls[0] % 4096 == 0 and time.time() - t_start > MAX_SOLVE_SECONDS):
                raise RuntimeError("the surface does not reach a steady state")
            return self.rhs(t, y)

        ode = solve_ivp(guarded, (0, 1e9), th0, method="BDF", jac=self.jac, rtol=1e-9, atol=1e-18)
        th = np.maximum(ode.y[:, -1], 1e-80)
        polished = self._newton(th)
        return th if polished is None else polished

    def check(self, theta):
        """Largest net production of a surface species relative to that species' own turnover."""
        rf, rr = self.rates(theta)
        return float(np.max(np.abs(NU_S @ (rf - rr)) / (ABS_NU @ (rf + rr) + 1e-300)))

    def gas_rates(self, theta):
        """Net formation of each gas species, mol per mol of sites per second."""
        rf, rr = self.rates(theta)
        return dict(zip(GAS, NU_G @ (rf - rr))), rf - rr


def methanol_rate(t, fug, co2_share, shift=None, start=None, phi=None, detail=False, species=None, crowd=None):
    """mol CH3OH per kg per hour at the published site quantity."""
    par = parameters(rwgs=co2_share > 0.65, shift=shift, species=species)
    s = Surface(t, fug, zinc_coverage(co2_share) if phi is None else phi, par, crowd)
    th = s.solve(start)
    g, net = s.gas_rates(th)
    rate = g["meoh"] * N_SITES * 3600.0
    if detail:
        return rate, th, net, s.check(th), g
    return rate, th


# ----------------------------------------------------------------- re-implementation checks

def check_thermodynamics():
    """Sums over each global route must return the Gibbs energy parameters of the supplement."""
    rows = []
    for name, route in ROUTES.items():
        a1 = sum(z * (PAR[n - 1, 1] - PAR[n - 1, 4]) for n, z in route.items())
        a2 = -sum(z * (PAR[n - 1, 0] - PAR[n - 1, 3]) for n, z in route.items()) * 1e-3
        a3 = -R * sum(z * (PAR[n - 1, 2] - PAR[n - 1, 5]) for n, z in route.items())
        ref = GIBBS[name.split(",")[0]]
        rows.append(dict(route=name, A1=a1, A1_paper=ref[0], A2_1e3=a2 * 1e3, A2_paper_1e3=ref[1] * 1e3,
                         A3_1e3=a3 * 1e3, A3_paper_1e3=ref[2] * 1e3))
    return pd.DataFrame(rows)


def k_gas(t):
    """Equilibrium constants implied by the model's own thermodynamics (bar units)."""
    return {n: float(np.exp(-(a1 + a2 * t + a3 * t * np.log(t)) / (R * t))) for n, (a1, a2, a3) in GIBBS.items()}


def check_equilibrium(t=523.15, p=50.0):
    """At a gas composition in equilibrium, every net gas rate must vanish."""
    K = k_gas(t)
    k1, k3 = K["CO + 2 H2 = CH3OH"], K["CO + H2O = CO2 + H2"]

    def f(x):
        e1, e3 = x                                     # extents of CO hydrogenation and of the shift
        n = dict(h2=0.7 - 2 * e1 + e3, co=0.2 - e1 - e3, co2=0.1 + e3, meoh=e1, h2o=0.02 - e3)
        tot = sum(n.values())
        y = {k: v / tot * p for k, v in n.items()}
        return [np.log(y["meoh"] / (y["co"] * y["h2"] ** 2 * k1)), np.log(y["co2"] * y["h2"] / (y["co"] * y["h2o"] * k3))], y

    sol = root(lambda x: f(x)[0], [0.05, 0.005], method="hybr")
    y = f(sol.x)[1]
    rate, th, net, res, g = methanol_rate(t, y, 0.33, detail=True)
    rf, _ = Surface(t, y, 0.5, parameters()).rates(th)
    return dict(converged=bool(sol.success), largest_net_over_forward=float(np.max(np.abs(net) / np.maximum(rf, 1e-300))))


# Rows 1-45 of Table S1 of the supplement (the authors' own fixed-bed runs): pressure (bar),
# flow (mL/min at standard conditions), temperature (C), feed H2, CO, CO2 (% v/v, balance N2),
# measured outlet CO, CO2, CH3OH (% v/v). Catalyst mass 1.50 g.
PFR_ROWS = """41,600,220,35.33,11.51,2.68,10.9,2.58,0.77
41,600,235,35.33,11.51,2.68,10.82,2.61,1.13
41,600,250,35.33,11.51,2.68,10.47,2.66,1.65
41,800,220,35.32,11.55,2.68,11.11,2.58,0.58
41,800,235,35.32,11.55,2.68,11.02,2.60,0.87
41,800,250,35.32,11.55,2.68,10.69,2.64,1.34
41,600,220,35.37,8.61,5.50,8.23,5.28,0.80
41,600,235,35.37,8.61,5.50,8.11,5.32,1.11
41,600,250,35.37,8.61,5.50,7.83,5.41,1.52
41,800,220,35.36,8.63,5.50,8.43,5.26,0.62
41,800,235,35.36,8.63,5.50,8.31,5.29,0.86
41,800,250,35.36,8.63,5.50,8.12,5.37,1.24
41,600,220,35.34,5.80,8.37,5.55,7.98,0.78
41,600,235,35.34,5.80,8.37,5.49,7.98,1.02
41,600,250,35.34,5.80,8.37,5.34,7.99,1.23
41,800,220,35.36,5.75,8.37,5.65,7.97,0.63
41,800,235,35.36,5.75,8.37,5.68,7.94,0.83
41,800,250,35.36,5.75,8.37,5.55,7.98,1.03
41,600,210,45.38,12.94,1.34,12.71,1.25,0.54
41,600,220,45.38,12.94,1.34,12.65,1.28,0.74
41,600,230,45.38,12.94,1.34,12.45,1.30,1.12
41,600,240,45.38,12.94,1.34,12.13,1.32,1.59
41,600,250,45.38,12.94,1.34,11.78,1.34,2.02
41,600,260,45.38,12.94,1.34,11.59,1.36,2.27
41,800,210,45.34,13.01,1.35,12.83,1.26,0.39
41,800,220,45.34,13.01,1.35,12.73,1.28,0.54
41,800,230,45.34,13.01,1.35,12.64,1.29,0.83
41,800,240,45.34,13.01,1.35,12.36,1.31,1.19
41,800,250,45.34,13.01,1.35,12.09,1.33,1.61
41,800,260,45.34,13.01,1.35,11.87,1.35,1.89
41,600,210,45.32,11.71,2.69,11.48,2.59,0.51
41,600,220,45.32,11.71,2.69,11.35,2.56,0.79
41,600,230,45.32,11.71,2.69,11.03,2.59,1.16
41,600,240,45.32,11.71,2.69,10.68,2.62,1.70
41,600,250,45.32,11.71,2.69,10.26,2.65,2.21
41,600,260,45.32,11.71,2.69,10.05,2.68,2.51
41,800,210,45.29,11.76,2.70,11.62,2.56,0.39
41,800,220,45.29,11.76,2.70,11.49,2.55,0.59
41,800,230,45.29,11.76,2.70,11.32,2.57,0.88
41,800,240,45.29,11.76,2.70,11.00,2.60,1.27
41,800,250,45.29,11.76,2.70,10.63,2.62,1.74
41,800,260,45.29,11.76,2.70,10.34,2.65,2.09
41,1000,210,45.26,11.79,2.71,11.72,2.56,0.32
41,1000,220,45.26,11.79,2.71,11.56,2.55,0.47
41,1000,230,45.26,11.79,2.71,11.43,2.56,0.70"""


def fixed_bed(p, flow_ml_min, t_c, h2, co, co2, m_cat=1.5e-3, t_std=298.15, p_std=1.0, shift=None, species=None, n_sites=N_SITES):
    """Isothermal plug flow with the surface at steady state along the bed. Returns outlet % v/v."""
    t = t_c + 273.15
    n_tot = flow_ml_min * 1e-6 / 60 * p_std * 1e5 / (8.31446 * t_std)        # mol/s
    n0 = np.array([h2, co, co2, 0.0, 0.0, 100 - h2 - co - co2]) / 100 * n_tot  # GAS order + N2
    share = co2 / (co + co2)
    par = parameters(rwgs=share > 0.65, shift=shift, species=species)
    phi = zinc_coverage(share)
    state = {"th": None}

    def rhs(_, n):
        y = np.maximum(n, 1e-30) / n.sum() * p
        s = Surface(t, dict(zip(GAS, y[:5])), phi, par)
        th = s.solve(state["th"])
        state["th"] = th
        g, _ = s.gas_rates(th)
        return np.append(np.array([g[k] for k in GAS]) * n_sites, 0.0)       # mol/s per kg

    sol = solve_ivp(rhs, (0, m_cat), n0, method="LSODA", rtol=1e-6, atol=1e-14)
    n = sol.y[:, -1]
    return dict(zip(["h2", "co", "co2", "meoh", "h2o", "n2"], 100 * n / n.sum()))


def check_fixed_bed(t_std=298.15, shift=None, species=None, n_sites=N_SITES):
    rows = []
    for line in PFR_ROWS.splitlines():
        p, fl, tc, h2, co, co2, co_o, co2_o, me_o = map(float, line.split(","))
        out = fixed_bed(p, fl, tc, h2, co, co2, t_std=t_std, shift=shift, species=species, n_sites=n_sites)
        rows.append(dict(p_bar=p, flow=fl, t_c=tc, co2_share=co2 / (co + co2), meoh_measured=me_o, meoh_model=out["meoh"],
                         co_measured=co_o, co_model=out["co"], co2_measured=co2_o, co2_model=out["co2"]))
    d = pd.DataFrame(rows)
    for s in ("meoh", "co", "co2"):
        d[s + "_err"] = (d[s + "_model"] / d[s + "_measured"] - 1).abs() * 100
    return d


# ----------------------------------------------------------------- the reactor data

def predict(U, shift=None, phi=None, fug=None, species=None, crowd=None):
    """Methanol rate (mol/h/kg) for each period of the reactor table, plus what the surface does."""
    p = classic.gas(U) if fug is None else fug
    share = (U.x_co2 / (U.x_co + U.x_co2)).to_numpy()
    out, th = [], None
    order = np.argsort(U.t_k.to_numpy())
    res = [None] * len(U)
    for i in order:
        f = {g: float(p[g][i]) for g in GAS}
        if phi is None:
            phi_i = None
        elif np.ndim(phi) == 2:                                    # a pair (Cu share, Cu/Zn share) per period
            phi_i = (float(phi[i][0]), float(phi[i][1]))
        else:
            phi_i = float(np.asarray(phi)[i] if np.ndim(phi) else phi)     # one value or one per period
        rate, th, net, chk, g = methanol_rate(float(U.t_k.iloc[i]), f, float(share[i]), shift=shift, start=th,
                                              phi=phi_i, detail=True, species=species, crowd=crowd)
        cov = dict(zip(SURF, th))
        res[i] = dict(rate=rate, residual=chk, co2_share=share[i], zinc=zinc_coverage(share[i]) if phi is None else phi_i,
                      from_site_b=net[6] / (net[5] + net[6]), co_route=net[9] / (net[5] + net[6]),
                      HCOO_a=cov["HCOO_a"], HCOO_b=cov["HCOO_b"], CO_a=cov["CO_a"], free_a=cov["*a"], free_b=cov["*b"],
                      H3CO_b=cov["H3CO_b"], H_c=cov["H_c"], OH_c=cov["OH_c"], free_c=cov["*c"])
    return pd.DataFrame(res, index=U.index)


def rate_control(U, rows=None, delta=0.5):
    """Degree of rate control of each step for methanol: -RT d ln r / d E, both barriers moved together."""
    idx = list(U.index) if rows is None else rows
    V = U.loc[idx].reset_index(drop=True)
    base = predict(V).rate.to_numpy()
    out = {}
    for no in range(1, N_R + 1):
        up = predict(V, shift={no: delta}).rate.to_numpy()
        dn = predict(V, shift={no: -delta}).rate.to_numpy()
        out[no] = -R * V.t_k.to_numpy() * (np.log(up) - np.log(dn)) / (2 * delta)
    return pd.DataFrame(out), base


def score(U, pred, label):
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    ref = (U.ref_point == 1).to_numpy()
    cal = classic.calibrated(pred, U)
    row = dict(model=label, absolute_ratio=float(np.exp(np.mean(np.log(pred[ref] / truth[ref])))),
               **classic.err(cal[test], truth[test]))
    fp = dict(model=label, **classic.fingerprint(np.log(pred), U, False))
    return row, fp, cal


def verdict(row, fp, measured):
    m1 = row["median"] < 51.36
    m2 = "as good as a fitted classical law" if row["median"] <= 10 else ("useful" if row["median"] <= 20 else "not useful")
    parts = dict(Ea=abs(fp["Ea_kJ"] - measured["Ea_kJ"]) <= 20, h2=abs(fp["n_h2"] - measured["n_h2"]) <= 0.3,
                 co=abs(fp["n_co"] - measured["n_co"]) <= 0.3, co2=abs(fp["n_co2"]) <= 0.3)
    return dict(M1_beats_null=bool(m1), M2=m2, M3_fingerprint=bool(all(parts.values())), M3_parts=parts)


def main(path, out_dir=None, quiet=False):
    U = classic.load(path)
    P = predict(U)
    pred = P.rate.to_numpy()
    row, fp, cal = score(U, pred, "Campos 2021 microkinetic model, published parameters")
    s1, f1, d1 = classic.main(path, None, quiet=True)
    scores = pd.concat([s1, pd.DataFrame([row])], ignore_index=True)
    fps = pd.concat([f1, pd.DataFrame([fp])], ignore_index=True)
    measured = f1.iloc[0].to_dict()
    v = verdict(row, fp, measured)
    detail = d1.copy()
    detail["microkinetic"] = cal
    detail["microkinetic_raw"] = pred
    detail = pd.concat([detail, P.drop(columns="rate")], axis=1)
    if not quiet:
        pd.set_option("display.width", 220)
        print(f"code version {VERSION}; {N_R} steps, {N_S} surface species; worst steady-state residual {P.residual.max():.1e}")
        print("\nRate away from the reference point (% error), one calibration number per charge")
        print(scores.round(2).to_string(index=False))
        print("\nKinetic fingerprint")
        print(fps.round(2).to_string(index=False))
        print("\nRules written before the run:", v)
    if out_dir:
        scores.to_csv(f"{out_dir}/phase2_scores.csv", index=False)
        fps.to_csv(f"{out_dir}/phase2_fingerprint.csv", index=False)
        detail.to_csv(f"{out_dir}/phase2_detail.csv", index=False)
    return scores, fps, detail, v


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else None)


# ----------------------------------------------------------------- sensitivity and diagnostics

# Critical temperature (K), critical pressure (bar), acentric factor. Hydrogen carries the
# effective acentric factor -0.05 named in the paper. Binary interaction parameters are zero here.
CRIT = dict(h2=(33.19, 13.13, -0.05), co=(132.92, 34.99, 0.048), co2=(304.21, 73.83, 0.224),
            meoh=(512.6, 80.97, 0.565), h2o=(647.1, 220.64, 0.345), n2=(126.2, 33.98, 0.037))


def fugacity(t, partial):
    """Peng-Robinson fugacities (bar) of a gas mixture given partial pressures (bar), kij = 0."""
    names = list(CRIT)
    p = float(sum(partial[n] for n in names))
    y = np.array([partial[n] / p for n in names])
    tc, pc, w = (np.array([CRIT[n][i] for n in names]) for i in range(3))
    rg = 83.1446                                                    # cm3 bar / mol / K
    kappa = 0.37464 + 1.54226 * w - 0.26992 * w ** 2
    a = 0.45724 * rg ** 2 * tc ** 2 / pc * (1 + kappa * (1 - np.sqrt(t / tc))) ** 2
    b = 0.07780 * rg * tc / pc
    am = np.sqrt(np.outer(a, a))
    a_mix, b_mix = y @ am @ y, y @ b
    A, B = a_mix * p / (rg * t) ** 2, b_mix * p / (rg * t)
    z = np.roots([1, -(1 - B), A - 3 * B ** 2 - 2 * B, -(A * B - B ** 2 - B ** 3)])
    z = float(np.max(z[np.abs(z.imag) < 1e-9].real))
    s2 = np.sqrt(2.0)
    ln_phi = b / b_mix * (z - 1) - np.log(z - B) - A / (2 * s2 * B) * (2 * (am @ y) / a_mix - b / b_mix) * np.log(
        (z + (1 + s2) * B) / (z + (1 - s2) * B))
    return {n: float(np.exp(ln_phi[i]) * partial[n]) for i, n in enumerate(names)}


def gas_fugacities(U):
    p = classic.gas(U)
    p["n2"] = U.p_n2_bar.clip(lower=1e-6).to_numpy()
    out = {g: np.zeros(len(U)) for g in GAS}
    for i in range(len(U)):
        f = fugacity(float(U.t_k.iloc[i]), {k: float(v[i]) for k, v in p.items()})
        for g in GAS:
            out[g][i] = f[g]
    return out


def by_condition(U, cal):
    """Error per distinct operating condition: repeated periods of one condition count once."""
    T = U[U.ref_point == 0].copy()
    T["pred"] = cal[T.index]
    share = T.x_co2 / (T.x_co + T.x_co2)
    key = [T.charge, (T.t_reactor_c / 3).round(), (T.p_bar / 5).round(), (share * 20).round(), (T.p_h2_bar / 2).round()]
    g = T.groupby(key).apply(lambda d: pd.Series(dict(n=len(d), err=100 * abs(d.pred.mean() / d.rate_fresh.mean() - 1))))
    return g.reset_index(drop=True)


def extras(path):
    """Checks made after the verdict: repeats counted once, real-gas fugacities, other Zn coverages."""
    U = classic.load(path)
    base = predict(U).rate.to_numpy()
    cal = classic.calibrated(base, U)
    _, _, d1 = classic.main(path, None, quiet=True)
    once = {name: float(by_condition(U, c).err.median()) for name, c in
            (("microkinetic", cal), ("Graaf 1988", d1["Graaf 1988"].to_numpy()), ("power law", d1["power law"].to_numpy()),
             ("null rule", classic.calibrated(np.ones(len(U)), U)))}
    rows = []
    r, fp, _ = score(U, predict(U, fug=gas_fugacities(U)).rate.to_numpy(), "Peng-Robinson fugacities, published Zn coverage")
    rows.append(dict(r, **fp))
    for phi in (0.1, 0.3, 0.5, 0.7, 0.9):
        r, fp, _ = score(U, predict(U, phi=phi).rate.to_numpy(), f"Zn coverage {phi:.2f} for all periods")
        rows.append(dict(r, **fp))
    return once, pd.DataFrame(rows)


def figure(detail_csv, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    d = pd.read_csv(detail_csv)
    t = d[d.ref_point == 0]
    lo, hi = t.rate_fresh.min() * 0.6, t.rate_fresh.max() * 1.6
    fig, ax = plt.subplots(figsize=(5.6, 5.3))
    x = np.array([lo, hi])
    ax.fill_between(x, 0.8 * x, 1.2 * x, color="#9aa5b1", alpha=0.25, lw=0, label="±20 %")
    ax.plot(x, x, color="#5c6670", lw=1)
    for name, col, mk, lab in (("Graaf 1988", "#2a6fb0", "o", "Graaf 1988, fitted law"),
                               ("microkinetic", "#b8457f", "D", "microkinetic model from DFT")):
        e = np.median(100 * np.abs(t[name] / t.rate_fresh - 1))
        ax.scatter(t.rate_fresh, t[name], s=30, color=col, marker=mk, edgecolor="white", linewidth=0.7,
                   label=f"{lab}  (median {e:.0f} %)", zorder=3)
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(lo, hi); ax.set_ylim(lo, hi); ax.set_aspect("equal")
    ax.set_xlabel("Measured methanol rate at activity 1 (mol h$^{-1}$ kg$^{-1}$)")
    ax.set_ylabel("Predicted, one calibration number per charge")
    ax.set_title("A model built from atomic calculations on the same data", loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25, which="both"); ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path
