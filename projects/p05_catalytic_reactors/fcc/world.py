"""Project 9: the simulated world of phase 2 - new catalysts, settled yields, test-run noise."""
import numpy as np
from numba import njit
import fccsim as S

YIELDS = ["dry_gas", "lpg", "gasoline", "lco", "heavy", "coke"]
WINDOW = {"Tr": (950.0, 990.0), "T2": (580.0, 650.0), "Treg": (1230.0, 1280.0), "F3": (150.0, 180.0), "API": (22.0, 28.0)}
BASE = np.array([969.0, 616.0, 1250.0, 165.0, 25.0])
# repeat scatter of the TU Wien pilot runs (PROGRAM.md, phase 2): relative for the gases, absolute wt% for the rest
NOISE_REL_GAS, NOISE_ABS = 0.0194, {"gasoline": 0.89, "lco": 0.315, "heavy": 0.30, "coke": 0.135}
SD = dict(activity=0.15, coke=0.15, gas=0.15, decay=0.15, gamma=0.03, reaction=0.10, energy=2.0)      # see PROGRAM.md: reduced before any method was run
_PI = np.array([p[0] for p in S.PAIRS]); _PJ = np.array([p[1] for p in S.PAIRS])


@njit(cache=True)
def _settled(cond, A, E, kmul, e_shift, gas, coke, decay_beta, decay_gamma, pi, pj, MW, t_ref, P5):
    """Lump yields (wt% of feed, 11 lumps) and catalyst-to-oil ratio of the settled unit for each row of
    cond = (riser degF, preheat degF, regenerator degF, feed lb/s, API)."""
    n = cond.shape[0]
    out = np.zeros((n, 12))
    a0 = np.zeros(11); a0[0] = 2.24167820089635
    for r in range(n):
        Tr, T2, Treg, F3, API = cond[r, 0], cond[r, 1], cond[r, 2], cond[r, 3], cond[r, 4]
        g = API / 25.0
        heat = 172.7 + 3.0 * (Tr - 999.0) + 0.81 * g ** (-0.1) * (Tr - 999.0) + 309.0 * g ** (-0.15) - 0.82 * g ** (-0.1) * (T2 - 700.0)
        Frgc = F3 * heat / (0.31 * (Treg - Tr))                      # riser heat balance of FCC.m at steady state
        vris = F3 / 0.57 + Frgc / 68.0
        Wris = Frgc * 9.6 * 60.0 / vris
        T = (Tr - 32) * 5 / 9 + 273.15
        K = np.zeros((11, 11))
        for q in range(50):
            k = A[q] * np.exp(-(E[q] + e_shift[q]) / (8.314e-3 * T) + e_shift[q] / (8.314e-3 * t_ref)) * kmul[q]
            if 4 <= q <= 8: k *= g ** 0.15 * gas
            if q == 9: k *= g ** (-0.15) * coke
            K[pi[q], pi[q]] -= k
            K[pj[q], pi[q]] += MW[pi[q]] / MW[pj[q]] * k
        a, _ = S._riser(K, a0, F3, 0.0, vris, Tr, Wris, Frgc, P5 + 9.5, decay_beta, decay_gamma)
        out[r, :11] = a * MW / 10.0
        out[r, 11] = Frgc / F3
    return out


def settled(cond, cat=S.DEFAULT, P5=24.9):
    """Six yields (wt% of feed) at the settled unit for each condition row; also the catalyst-to-oil ratio."""
    cond = np.atleast_2d(np.asarray(cond, float))
    L = _settled(cond, S.A_PRE, S.E_ACT, cat.k_scale * cat.activity, cat.e_shift, cat.gas, cat.coke, cat.decay_beta, cat.decay_gamma,
                 _PI, _PJ, S.MW, S.T_REF, P5)
    Y = np.c_[L[:, 9] + L[:, 8], L[:, 7] + L[:, 6], L[:, 5] + L[:, 4], L[:, 3], L[:, 2] + L[:, 1] + L[:, 0], L[:, 10]]
    return Y, L[:, 11]


def draw_catalyst(rng, mismatch=1.0, widen=1.0, slopes=1.0):
    """A new catalyst: four broad changes (scaled by `widen`) and, scaled by `mismatch`, changes of single reactions that four
    knobs cannot describe."""
    w = widen
    return S.Catalyst(activity=np.exp(rng.normal(0, w * SD["activity"])), coke=np.exp(rng.normal(0, w * SD["coke"])), gas=np.exp(rng.normal(0, w * SD["gas"])),
                      decay_beta=470.259556216469 * np.exp(rng.normal(0, w * SD["decay"])), decay_gamma=0.652185139926354 + rng.normal(0, w * SD["gamma"]),
                      k_scale=np.exp(rng.normal(0, SD["reaction"] * mismatch * w, 50)), e_shift=rng.normal(0, SD["energy"] * mismatch * w * slopes, 50))


def draw_conditions(rng, n):
    lo = np.array([v[0] for v in WINDOW.values()]); hi = np.array([v[1] for v in WINDOW.values()])
    return lo + (hi - lo) * rng.random((n, 5))


def scale(cond):
    lo = np.array([v[0] for v in WINDOW.values()]); hi = np.array([v[1] for v in WINDOW.values()])
    return (np.atleast_2d(cond) - lo) / (hi - lo)


def noise_sd(Y):
    return np.c_[NOISE_REL_GAS * Y[:, 0], NOISE_REL_GAS * Y[:, 1], np.full(len(Y), NOISE_ABS["gasoline"]), np.full(len(Y), NOISE_ABS["lco"]),
                 np.full(len(Y), NOISE_ABS["heavy"]), np.full(len(Y), NOISE_ABS["coke"])]


def knobs(theta):
    """The engineer's model: published kinetics with four knobs (log activity, coke, gas, decay)."""
    return S.Catalyst(activity=np.exp(theta[0]), coke=np.exp(theta[1]), gas=np.exp(theta[2]), decay_beta=470.259556216469 * np.exp(theta[3]))


def check_direct(n=20, seed=5, hours=24.0):
    """B1: the direct function against the full dynamic unit at random points and catalysts."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(n):
        cat, c = draw_catalyst(rng), draw_conditions(rng, 1)[0]
        u, d = S.U0.copy(), S.DIST0.copy()
        u[14], u[9], u[12], u[0], d[1] = c[0], c[1], c[2], c[3], c[4]
        try:
            x, yp, drift = S.settle(hours, dist=d, u=u, cat=cat)
            y = S.yields(yp, c[3]); full = np.array([y[k] for k in YIELDS]); o = dict(zip(S.YP, yp))
            held = abs(o["Tr"] - c[0]) < 0.5 and abs(o["Treg"] - c[2]) < 0.5 and abs(o["T2"] - c[1]) < 0.5 and drift < 1e-3
        except Exception:
            full, held, o = np.full(6, np.nan), False, {"O2_pct": np.nan, "Crgc": np.nan}
        direct = settled(c, cat)[0][0]
        rows.append(dict(point=i, held=held, worst_gap=np.nanmax(np.abs(full - direct)) if held else np.nan, o2=o["O2_pct"], coke_regen=100 * o["Crgc"]))
    return rows
