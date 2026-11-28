"""Project 8, phase 7: virtual catalysts.

Every draw of the atomic energies inside their uncertainty is one virtual catalyst. The learner is the
posterior over virtual catalysts given whatever measurements it is shown.

    python virtual.py MODEL_TABLE_CSV OUT_DIR
"""
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import classic
import micro

EV = 96.485
ADS = [n for n in micro.SURF if not n.startswith("*")]            # 20 adsorbed species
N_E = len(ADS) + micro.N_R                                        # 45 energies
PRIOR = 0.085 * EV
NOISE_A, NOISE_B = 0.06, 0.10
HERE = os.path.dirname(os.path.abspath(__file__))
_U = None


def split(theta):
    return dict(species={n: float(v) for n, v in zip(ADS, theta[:len(ADS)])},
                shift={s[0]: float(v) for s, v in zip(micro.STEPS, theta[len(ADS):N_E])})


def phi_of(x):
    return 0.05 + 0.90 / (1 + np.exp(-x))                         # zinc share between 0.05 and 0.95


# ----------------------------------------------------------------------- stage A: our reactor
def rates_a(U, x):
    return micro.predict(U, phi=float(phi_of(x[N_E])), **split(x)).rate.to_numpy()


def resid_a(x, U, train):
    raw = rates_a(U, x)
    if not np.all(np.isfinite(raw)) or np.any(raw <= 0):
        return np.full(int(train.sum()) + N_E, 1e3)
    cal = classic.calibrated(raw, U)
    return np.concatenate([(np.log(cal) - np.log(U.rate_fresh.to_numpy()))[train] / NOISE_A, x[:N_E] / PRIOR])


def fit_a(U, train, start=None, max_nfev=12):
    x0 = np.zeros(N_E + 1) if start is None else np.asarray(start, float)
    sol = least_squares(resid_a, x0, args=(U, train), x_scale=np.r_[np.full(N_E, PRIOR), 1.0], diff_step=1e-2,
                        xtol=1e-4, ftol=1e-4, max_nfev=max_nfev)
    return sol.x, sol


def posterior(sol, n, seed=0):
    """Gaussian around the best fit; the zinc share keeps its own (broad) spread."""
    J = sol.jac
    H = J.T @ J + np.diag(np.r_[np.zeros(N_E), 1e-2])
    cov = np.linalg.inv(H)
    L = np.linalg.cholesky((cov + cov.T) / 2 + 1e-9 * np.eye(len(cov)))
    rng = np.random.default_rng(seed)
    return sol.x + rng.normal(size=(n, len(sol.x))) @ L.T


# ----------------------------------------------------------------------- fixed bed, fast
_WARM = [None]


def bed_curve(p, flow_ml_min, t_c, h2, co, co2, par, phi, n_grid, m_cat=1.5e-3, rtol=2e-3, max_calls=20000, max_seconds=1800.0):
    """Outlet methanol (% v/v) for every site quantity in n_grid from one pass: the bed is integrated in
    'site quantity x mass', so a larger site quantity is the same bed further along. Adaptive explicit steps."""
    from scipy.integrate import solve_ivp
    t = t_c + 273.15
    n_tot = flow_ml_min * 1e-6 / 60 * 1e5 / (8.31446 * 298.15)
    n0 = np.array([h2, co, co2, 0.0, 0.0, 100 - h2 - co - co2]) / 100 * n_tot
    th = [_WARM[0]]                                               # start from the inlet surface of the previous bed

    import time
    calls, t0 = [0], time.time()

    def rhs(_, nn):
        calls[0] += 1
        if calls[0] > max_calls or time.time() - t0 > max_seconds:
            raise RuntimeError("the bed needs too many steps")
        nn = np.maximum(nn, 1e-12 * n_tot)
        y = nn / nn.sum() * p
        s = micro.Surface(t, dict(zip(micro.GAS, y[:5])), phi(y[:5], t) if callable(phi) else phi, par)
        th[0] = s.solve(th[0])
        if calls[0] == 1:
            _WARM[0] = th[0]                                       # an inlet surface (no products yet) for the next bed
        g, _g = s.gas_rates(th[0])
        return np.append(np.array([g[k] for k in micro.GAS]), 0.0)

    w = np.asarray(n_grid) * m_cat
    sol = solve_ivp(rhs, (0.0, w[-1]), n0, method="RK23", t_eval=w, rtol=rtol, atol=1e-6 * n_tot, first_step=w[0] * 1e-3)
    if not sol.success:
        raise RuntimeError(sol.message)
    return 100 * sol.y[3] / sol.y.sum(axis=0)


def load_runs():
    cols = ["p", "flow", "t_c", "h2", "co", "co2", "co_out", "co2_out", "meoh_out"]
    a = pd.DataFrame([list(map(float, l.split(","))) for l in micro.PFR_ROWS.splitlines()], columns=cols)
    b = pd.read_csv(f"{HERE}/data/campos_table_s1_rows46_on.csv", header=None, names=cols)
    d = pd.concat([a, b], ignore_index=True)
    carbon = (d.co_out + d.co2_out + d.meoh_out) / (1 + 2 * d.meoh_out / 100) / (d.co + d.co2)
    d = d[(carbon - 1).abs() <= 0.05].reset_index(drop=True)
    d["share"] = d.co2 / (d.co + d.co2)
    d["sector"] = np.where(d.share < 0.001, "no CO2", np.where(d.share <= 0.65, "CO + CO2", "CO2-rich"))
    d["zinc_class"] = np.where(d.share < 0.001, "no CO2", np.where(d.share <= 0.90, "mixed", "CO2 only"))   # published boundaries
    return d


def load_c():
    """Third laboratory: Slotboom et al. 2020, fixed bed, CO2 + H2 feed. Same column names as load_runs."""
    d = pd.read_csv(f"{HERE}/data/slotboom_2020_pfr.csv")
    R = pd.DataFrame(dict(p=d.P.astype(float), flow=d.phiV * 298.15 / (d.T0_in + 273.15), t_c=d["T"], h2=d.H2_in, co=d.CO_in,
                          co2=d.CO2_in, meoh_out=d.MeOH_out, m_cat=np.pi / 4 * d.d ** 2 * d.L * d.Density, no=d.No))
    R["share"] = R.co2 / (R.co + R.co2)
    R["sector"] = "CO2-rich"
    R["zinc_class"] = np.where(R.share < 0.001, "no CO2", np.where(R.share <= 0.90, "mixed", "CO2 only"))
    return R


LABS = {"b": load_runs, "c": load_c}
N_GRID = np.round(np.arange(0.25, 2.501, 0.25), 2)
PHI_GRID = np.array([0.15, 0.35, 0.50, 0.65, 0.80, 0.95])


def _member(args):
    """Outlet methanol of every run for one set of energies: array [phi, n, run]. A virtual catalyst whose bed
    cannot be integrated (too many steps, or more than `budget` seconds in all) is given up as a whole: all NaN."""
    import time
    x, phis = args[0], args[1]
    budget = args[2] if len(args) > 2 else 14400.0
    R = LABS[args[3] if len(args) > 3 else "b"]()
    mass = R.m_cat.to_numpy() if "m_cat" in R else np.full(len(R), 1.5e-3)
    kw = split(np.asarray(x))
    out = np.zeros((len(phis), len(N_GRID), len(R)))
    t0 = time.time()
    for j, r in enumerate(R.itertuples()):
        par = micro.parameters(rwgs=r.share > 0.65, **kw)
        for i, ph in enumerate(phis):
            try:
                out[i, :, j] = bed_curve(r.p, r.flow, r.t_c, r.h2, r.co, r.co2, par, ph, N_GRID, m_cat=mass[j])
            except Exception:                                    # noqa: BLE001
                return np.full_like(out, np.nan)
            if time.time() - t0 > budget:
                return np.full_like(out, np.nan)
    return out


def _member_saved(args):
    i, x, phis, parts, budget, lab = args
    f = f"{parts}/{i:03d}.npy"
    if not os.path.exists(f):
        np.save(f + ".tmp.npy", _member((x, phis, budget, lab)))
        os.replace(f + ".tmp.npy", f)                              # a part is either complete or absent
    return i


def cubes(members, phis, parts, workers=2, budget=14400.0, lab="b"):
    """One file per virtual catalyst, so a broken session resumes where it stopped."""
    os.makedirs(parts, exist_ok=True)
    with ProcessPoolExecutor(workers) as ex:
        for i in ex.map(_member_saved, [(i, m, phis, parts, budget, lab) for i, m in enumerate(members)]):
            print("virtual catalyst", i + 1, "of", len(members), flush=True)
    C = np.array([np.load(f"{parts}/{i:03d}.npy") for i in range(len(members))])
    keep = ~np.isnan(C).any(axis=(1, 2, 3))
    return C, keep


# ----------------------------------------------------------------------- V1: one experiment left out
def _fold(args):
    path, eid, max_nfev = args
    U = classic.load(path)
    test = (U.ref_point == 0).to_numpy()
    held = (U.eid == eid).to_numpy()
    x, sol = fit_a(U, test & ~held, max_nfev=max_nfev)
    cal = classic.calibrated(rates_a(U, x), U)
    return eid, cal[held & test], np.where(held & test)[0], float(sol.cost)


def repeats(U, tol_t=1.0, tol_p=0.02):
    """Scatter of the fresh rate between periods of one experiment at the same condition (% of their mean)."""
    out = []
    for _, g in U[U.ref_point == 0].groupby("eid"):
        g = g.reset_index(drop=True)
        for i in range(len(g)):
            for j in range(i + 1, len(g)):
                a, b = g.iloc[i], g.iloc[j]
                same = abs(a.t_k - b.t_k) <= tol_t and all(abs(np.log(a[c] / b[c])) <= tol_p
                                                           for c in ("p_co_bar", "p_co2_bar", "p_h2_bar"))
                if same:
                    out.append(100 * abs(a.rate_fresh - b.rate_fresh) / (0.5 * (a.rate_fresh + b.rate_fresh)))
    return np.array(out)


def v1(path, out_dir, workers=2, max_nfev=10, only=None):
    """Resumable: every finished fold is written to phase7_v1_folds.json."""
    U = classic.load(path)
    test = (U.ref_point == 0).to_numpy()
    truth = U.rate_fresh.to_numpy()
    store = f"{out_dir}/phase7_v1_folds.json"
    done = json.load(open(store)) if os.path.exists(store) else {}
    todo = [e for e in (U[test].eid.unique() if only is None else only) if e not in done]
    with ProcessPoolExecutor(workers) as ex:
        for eid, vals, idx, cost in ex.map(_fold, [(path, e, max_nfev) for e in todo]):
            done[eid] = dict(segment_id=[int(v) if isinstance(v, (int, np.integer)) else str(v) for v in U.segment_id.to_numpy()[idx]],
                             abs_err=[float(v) for v in 100 * np.abs(vals / truth[idx] - 1)])
            json.dump(done, open(store, "w"))
            print("fold", eid, np.round(done[eid]["abs_err"], 1), flush=True)
    err = np.full(len(U), np.nan)
    seg = {str(k): i for i, k in enumerate(U.segment_id.to_numpy())}
    for e, d in done.items():
        for sid, v in zip(d["segment_id"], d["abs_err"]):
            err[seg[str(sid)]] = v
    pd.DataFrame(dict(segment_id=U.segment_id, eid=U.eid, charge=U.charge, rate_fresh=U.rate_fresh, virtual_abs_err=err))[test] \
        .to_csv(f"{out_dir}/phase7_v1.csv", index=False)
    return err


# ----------------------------------------------------------------------- V2: single carbon source
def single_carbon(path):
    D = pd.read_csv(path)
    S = D[(D.settled == 1) & (D.feed_type != "co_and_co2") & D.activity.notna()].reset_index(drop=True).copy()
    for c in ("co", "co2", "h2"):
        S["ln_p_" + c] = np.log(S[f"p_{c}_bar"])
    S["ln_eq"] = np.log((1 - S.eq_co).clip(lower=0.05))
    S["rate_fresh"] = S.rate_meoh_mol_h_kg / S.activity
    return S


def _scale(raw_u, U, charge):
    ref = ((U.ref_point == 1) & (U.charge == charge)).to_numpy()
    return float(np.exp(np.mean(np.log(U.rate_fresh.to_numpy()[ref] / raw_u[ref]))))


def frozen5():
    x = np.zeros(N_E + 1)
    names = ADS + [s[0] for s in micro.STEPS]
    for key, v in zip(["HCOO_b", "HCOO_a", 11, 15, 17], [1.88, -8.83, 0.66, -0.20, -11.31]):
        x[names.index(key)] = v
    return x


def v2(path, members, out_dir=None):
    """members: array [n, 46]; row 0 is the best fit. Returns one row per period and learner."""
    U, S = classic.load(path), single_carbon(path)
    truth = S.rate_fresh.to_numpy()
    pub_phi = np.array([micro.zinc_coverage(x) for x in (S.x_co2 / (S.x_co + S.x_co2))])
    rows = {}

    def one(x, phi_s, phi_u):
        kw = split(x)
        raw_u = micro.predict(U, phi=phi_u, **kw).rate.to_numpy()
        raw_s = micro.predict(S, phi=phi_s, **kw).rate.to_numpy()
        return raw_s * _scale(raw_u, U, 5)

    rows["published energies"] = one(np.zeros(N_E), None, None)
    rows["phase 5 (five energies)"] = one(frozen5()[:N_E], None, None)
    P = np.array([one(m[:N_E], pub_phi, float(phi_of(m[N_E]))) for m in members])
    C = np.array([one(m[:N_E], float(phi_of(m[N_E])), float(phi_of(m[N_E]))) for m in members])
    rows["virtual catalysts, published zinc rule"] = np.median(P, axis=0)
    rows["virtual catalysts, envelope zinc share"] = np.median(C, axis=0)
    # classical comparators
    y = np.log(U.rate_fresh.to_numpy()) - U.ln_eq.to_numpy()
    ch = sorted(U.charge.unique())
    X = np.column_stack([U.inv_t, U.ln_p_co, U.ln_p_co2, U.ln_p_h2] + [(U.charge == c).astype(float) for c in ch])
    b = np.linalg.lstsq(X, y, rcond=None)[0]
    Xs = np.column_stack([S.inv_t, S.ln_p_co, S.ln_p_co2, S.ln_p_h2] + [(S.charge == c).astype(float) for c in ch])
    rows["power law (project 5 form)"] = np.exp(Xs @ b + S.ln_eq.to_numpy())
    g_u = classic.graaf(U.t_k.to_numpy(), classic.gas(U)) * 3600
    g_s = classic.graaf(S.t_k.to_numpy(), classic.gas(S)) * 3600
    rows["Graaf 1988"] = g_s * _scale(g_u, U, 5)
    T = S[["eid", "feed_type", "rate_fresh"]].copy()
    for k, v in rows.items():
        T[k] = v
    T["virtual lo"], T["virtual hi"] = np.quantile(P, 0.05, axis=0), np.quantile(P, 0.95, axis=0)
    E = pd.DataFrame({k: 100 * (v / truth - 1) for k, v in rows.items()}).round(1)
    E.insert(0, "feed", S.feed_type.to_numpy())
    if out_dir:
        T.to_csv(f"{out_dir}/phase7_v2.csv", index=False)
        E.to_csv(f"{out_dir}/phase7_v2_errors.csv", index=False)
    return T, E


# ----------------------------------------------------------------------- V3: a new catalyst from a few runs
PHI5 = np.array([0.10, 0.30, 0.50, 0.70, 0.90])
N_FINE = np.round(np.exp(np.linspace(np.log(0.25), np.log(2.5), 47)), 4)
SECTORS = ["no CO2", "CO + CO2", "CO2-rich"]
ZINC = ["no CO2", "mixed", "CO2 only"]
PUB_PHI = {"no CO2": 0.90, "mixed": 0.50, "CO2 only": 0.10}


def refine(cube):
    """[member, phi, n, run] on N_GRID -> the same on N_FINE, linear in ln n and ln outlet."""
    ln = np.log(np.clip(cube, 1e-12, None))
    f = np.empty(cube.shape[:2] + (len(N_FINE), cube.shape[3]))
    xi, x = np.log(N_FINE), np.log(N_GRID)
    j = np.clip(np.searchsorted(x, xi) - 1, 0, len(x) - 2)
    w = (xi - x[j]) / (x[j + 1] - x[j])
    f[:] = ln[:, :, j, :] * (1 - w)[None, None, :, None] + ln[:, :, j + 1, :] * w[None, None, :, None]
    return f                                                       # ln outlet methanol


def learn(lnc, R, shown, members, noise=NOISE_B, free_phi=True, unseen="prior"):
    """Posterior over (member, site quantity, zinc share per sector) from the shown runs; prediction for all runs.
    lnc: ln outlet [member, phi, n, run]. members: indices allowed. Returns median, lo, hi (% v/v)."""
    y = np.log(R.meoh_out.to_numpy())
    sec = R.zinc_class.to_numpy()
    L = lnc[members]                                               # [m, phi, n, run]
    logw_mn = np.zeros((len(members), L.shape[2]))
    post_phi = {}
    for s in ZINC:
        idx = [i for i in shown if sec[i] == s]
        free = free_phi and (bool(idx) or unseen == "prior")       # unseen == "published": no run of this class, no freedom
        prior = -0.5 * ((PHI5 - PUB_PHI[s]) / 0.2) ** 2 if free else np.where(np.isclose(PHI5, PUB_PHI[s]), 0.0, -np.inf)
        ll = prior[None, :, None] + (-0.5 * (((L[:, :, :, idx] - y[idx]) / noise) ** 2).sum(axis=3) if idx else 0.0)
        ll = np.broadcast_to(ll, L.shape[:3])
        mx = ll.max(axis=1, keepdims=True)
        logw_mn += (mx + np.log(np.exp(ll - mx).sum(axis=1, keepdims=True)))[:, 0, :]
        post_phi[s] = np.exp(ll - mx) / np.exp(ll - mx).sum(axis=1, keepdims=True)          # [m, phi, n]
    w_mn = np.exp(logw_mn - logw_mn.max())
    w_mn /= w_mn.sum()
    med, lo, hi = np.empty(len(R)), np.empty(len(R)), np.empty(len(R))
    for s in ZINC:
        w = (w_mn[:, None, :] * post_phi[s]).ravel()
        for i in np.where(sec == s)[0]:
            v = L[:, :, :, i].ravel()
            o = np.argsort(v)
            c = np.cumsum(w[o])
            # predictive distribution includes the measurement scatter through the quantiles of ln v +/- noise
            med[i] = v[o][np.searchsorted(c, 0.5)]
            m_, sd = np.sum(w * v), np.sqrt(max(np.sum(w * v ** 2) - np.sum(w * v) ** 2, 0) + noise ** 2)
            lo[i], hi[i] = m_ - 1.645 * sd, m_ + 1.645 * sd
    return np.exp(med), np.exp(lo), np.exp(hi)


def v3(lnc, R, ks=(3, 5, 10), repeats_=20, seed=0, n_draws=None):
    """lnc members: 0 published, 1 phase 5, 2 best fit, 3.. posterior draws."""
    rng = np.random.default_rng(seed)
    y = R.meoh_out.to_numpy()
    virt = list(range(2, lnc.shape[0] if n_draws is None else 3 + n_draws))
    learners = {"published energies": ([0], False), "phase 5 (five energies)": ([1], False),
                "best fit of our reactor, zinc free": ([2], True), "virtual catalysts": (virt, True)}
    rows = []
    for k in ks:
        for rep in range(repeats_):
            shown = rng.choice(len(R), k, replace=False)
            hidden = np.setdiff1d(np.arange(len(R)), shown)
            for name, (mem, free) in learners.items():
                med, lo, hi = learn(lnc, R, shown, mem, free_phi=free)
                e = 100 * np.abs(med / y - 1)
                row = dict(k=k, rep=rep, learner=name, all=float(np.mean(e[hidden])),
                           inside90=float(np.mean((y[hidden] >= lo[hidden]) & (y[hidden] <= hi[hidden]))))
                for s in SECTORS:
                    h = hidden[R.sector.to_numpy()[hidden] == s]
                    row[s] = float(np.mean(e[h]))
                rows.append(row)
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------- 7b: learning curve and choice of runs
def features(R):
    Z = np.column_stack([1000 / (R.t_c + 273.15), np.log(R.p), np.log(R.flow), R.h2, R.co, R.co2]).astype(float)
    return (Z - Z.mean(0)) / Z.std(0)


def _gp(Z, y, residual):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    import warnings
    k = ConstantKernel(0.1 if residual else 1.0, (1e-3, 1e2)) * RBF(np.ones(Z.shape[1]), (0.3, 30.0)) + WhiteKernel(0.01, (1e-4, 1.0))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GaussianProcessRegressor(k, normalize_y=not residual, random_state=0).fit(Z, y)


SURFACE = ["HCOO_a", "HCOO_b", "CO_a", "H3CO_b", "H_c", "OH_c", "*a", "*b", "*c"]


def surface_features(R):
    """State of the surface at the predicted outlet of each run, from one fixed model without switches:
    published energies, zinc share 0.5, no feed-dependent barrier, 2.00 mol/kg. Nothing is fitted."""
    from scipy.integrate import solve_ivp
    par = micro.parameters(rwgs=False)
    mass = R.m_cat.to_numpy() if "m_cat" in R else np.full(len(R), 1.5e-3)
    rows, th, th_in = [], [None], [None]
    for j, r in enumerate(R.itertuples()):
        th[0] = th_in[0]                                           # inlet surface of the previous run
        t = r.t_c + 273.15
        n_tot = r.flow * 1e-6 / 60 * 1e5 / (8.31446 * 298.15)
        n0 = np.array([r.h2, r.co, r.co2, 0.0, 0.0, 100 - r.h2 - r.co - r.co2]) / 100 * n_tot

        def surf(nn):
            nn = np.maximum(nn, 1e-12 * n_tot)
            s = micro.Surface(t, dict(zip(micro.GAS, (nn / nn.sum() * r.p)[:5])), 0.5, par)
            th[0] = s.solve(th[0])
            return s, th[0]

        def rhs(_, nn):
            s, cov = surf(nn)
            g, _g = s.gas_rates(cov)
            return np.append(np.array([g[k] for k in micro.GAS]), 0.0)

        th_in[0] = surf(n0)[1]
        w = micro.N_SITES * mass[j]
        sol = solve_ivp(rhs, (0.0, w), n0, method="RK23", rtol=2e-3, atol=1e-6 * n_tot, first_step=w * 1e-4)
        cov = dict(zip(micro.SURF, surf(sol.y[:, -1])[1]))
        rows.append([np.log(max(cov[k], 1e-30)) for k in SURFACE] + [1000 / t])
    Z = np.array(rows)
    sd = Z.std(0)
    return (Z - Z.mean(0)) / np.where(sd > 0, sd, 1.0)


def _gp2(Z, Zs, y):
    """Residual = f(conditions) + g(surface state); amplitudes and length scales from the marginal likelihood."""
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel
    import warnings

    class Part(RBF):                                               # an RBF that reads only some columns
        def __init__(self, length_scale=1.0, length_scale_bounds=(0.3, 30.0), cols=(0,)):
            super().__init__(length_scale, length_scale_bounds)
            self.cols = cols

        def __call__(self, X, Y=None, eval_gradient=False):
            c = list(self.cols)
            return super().__call__(np.asarray(X)[:, c], None if Y is None else np.asarray(Y)[:, c], eval_gradient)

    a, b = Z.shape[1], Zs.shape[1]
    k = (ConstantKernel(0.1, (1e-3, 1e2)) * Part(np.ones(a), (0.3, 30.0), tuple(range(a)))
         + ConstantKernel(0.1, (1e-3, 1e2)) * Part(np.ones(b), (0.3, 30.0), tuple(range(a, a + b))) + WhiteKernel(0.01, (1e-4, 1.0)))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return GaussianProcessRegressor(k, normalize_y=False, random_state=0).fit(np.hstack([Z, Zs]), y)


def languages(lnc, R, Z, Zs, shown, virt):
    """Phase 7d: conditions, surface and both, each with the wide zinc prior and with the published fallback."""
    y = np.log(R.meoh_out.to_numpy())
    out, both = {}, np.hstack([Z, Zs])
    for tag, unseen in (("", "prior"), (" | fallback", "published")):
        c = learn(lnc, R, shown, virt, unseen=unseen)[0]
        r = y[shown] - np.log(c[shown])
        out["atoms" + tag] = c
        out["conditions" + tag] = c * np.exp(_gp(Z[shown], r, True).predict(Z))
        out["surface" + tag] = c * np.exp(_gp(Zs[shown], r, True).predict(Zs))
        out["combined" + tag] = c * np.exp(_gp2(Z[shown], Zs[shown], r).predict(both))
    out["GP alone"] = np.exp(_gp(Z[shown], y[shown], False).predict(Z))
    out["published energies"] = learn(lnc, R, shown, [0], free_phi=False)[0]
    return out


def languages_curve(lnc, R, Z, Zs, virt, ks, repeats_=20, seed=0):
    rng = np.random.default_rng(seed)
    y, rows = R.meoh_out.to_numpy(), []
    for k in ks:
        for rep in range(repeats_):
            shown = rng.choice(len(R), k, replace=False)            # the same draws as phases 7b and 7c
            hidden = np.setdiff1d(np.arange(len(R)), shown)
            for name, pred in languages(lnc, R, Z, Zs, shown, virt).items():
                rows.append(dict(k=k, rep=rep, learner=name, all=float(np.mean(100 * np.abs(pred[hidden] / y[hidden] - 1)))))
        print("size", k, "done", flush=True)
    return pd.DataFrame(rows)


def languages_regions(lnc, R, Z, Zs, virt):
    y = R.meoh_out.to_numpy()
    hide = {"feeds without CO2": (R.sector == "no CO2").to_numpy(), "CO2-rich feeds": (R.sector == "CO2-rich").to_numpy(),
            "highest temperature": (R.t_c == R.t_c.max()).to_numpy(), "highest pressure": (R.p == R.p.max()).to_numpy()}
    rows = []
    for name, h in hide.items():
        P = languages(lnc, R, Z, Zs, np.where(~h)[0], virt)
        rows.append(dict(region=name, hidden=int(h.sum()), **{k: float(np.mean(100 * np.abs(v[h] / y[h] - 1))) for k, v in P.items()}))
    return pd.DataFrame(rows)


def learners_at(lnc, R, Z, shown, virt, Zs=None):
    """Predictions (% v/v) of every learner for all runs, from the shown runs only."""
    from sklearn.ensemble import GradientBoostingRegressor
    y = np.log(R.meoh_out.to_numpy())
    out = {}
    out["published energies"] = learn(lnc, R, shown, [0], free_phi=False)[0]
    c = learn(lnc, R, shown, virt)[0]
    out["virtual catalysts"] = c
    out["virtual catalysts + GP"] = c * np.exp(_gp(Z[shown], y[shown] - np.log(c[shown]), True).predict(Z))
    if Zs is not None:
        out["virtual catalysts + GP on the surface"] = c * np.exp(_gp(Zs[shown], y[shown] - np.log(c[shown]), True).predict(Zs))
    out["GP alone"] = np.exp(_gp(Z[shown], y[shown], False).predict(Z))
    out["boosting alone"] = np.exp(GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, random_state=0)
                                   .fit(Z[shown], y[shown]).predict(Z))
    return out


def design(lnc, R, virt, k_max, noise=NOISE_B):
    """Runs where the virtual catalysts disagree most, chosen greedily; no measurement is used."""
    zc = R.zinc_class.to_numpy()
    L = lnc[virt][:, :, ::4, :]                                     # [m, phi, n, run]
    m, _, n, r = L.shape
    cols, wts = [], []
    for a_, pa in enumerate(np.exp(-0.5 * ((PHI5 - PUB_PHI["mixed"]) / 0.2) ** 2)):
        for b_, pb in enumerate(np.exp(-0.5 * ((PHI5 - PUB_PHI["no CO2"]) / 0.2) ** 2)):
            X = np.where((zc == "no CO2")[None, None, :], L[:, b_], L[:, a_]).reshape(m * n, r)
            cols.append(X)
            wts.append(np.full(m * n, pa * pb))
    X, w = np.vstack(cols), np.concatenate(wts)
    w = w / w.sum()
    mu = w @ X
    S = (X - mu).T @ ((X - mu) * w[:, None]) + noise ** 2 * np.eye(r)
    chosen = []
    for _ in range(k_max):
        i = int(np.argmax(np.diag(S) - noise ** 2 * (np.diag(S) > 0)))
        chosen.append(i)
        S = S - np.outer(S[:, i], S[i, :]) / S[i, i]
        S[i, :] = S[:, i] = 0.0
    return chosen


def curve(lnc, R, ks=(5, 10, 20, 50, 100, 200), repeats_=20, seed=0):
    rng = np.random.default_rng(seed)
    Z, y, sec = features(R), R.meoh_out.to_numpy(), R.sector.to_numpy()
    virt = list(range(2, lnc.shape[0]))
    plan = design(lnc, R, virt, max(k for k in ks if k <= 20))
    rows = []

    def add(k, rep, how, shown):
        hidden = np.setdiff1d(np.arange(len(R)), shown)
        for name, pred in learners_at(lnc, R, Z, np.asarray(shown), virt).items():
            e = 100 * np.abs(pred / y - 1)
            rows.append(dict(k=k, rep=rep, choice=how, learner=name, all=float(e[hidden].mean()),
                             **{s_: float(e[hidden][sec[hidden] == s_].mean()) for s_ in SECTORS}))

    for k in ks:
        for rep in range(repeats_):
            add(k, rep, "random", rng.choice(len(R), k, replace=False))
        if k <= len(plan):
            add(k, 0, "designed", plan[:k])
    return pd.DataFrame(rows), plan


def features_c(R):
    Z = np.column_stack([1000 / (R.t_c + 273.15), np.log(R.p), np.log(R.flow / R.m_cat), R.h2, R.co2]).astype(float)
    return (Z - Z.mean(0)) / Z.std(0)


def zinc_posterior(lnc, R, shown, members, noise=NOISE_B):
    """Weight of each zinc share for the class of the shown runs (one class assumed), all else summed out."""
    y = np.log(R.meoh_out.to_numpy())
    cls = R.zinc_class.iloc[0]
    L = lnc[members]
    prior = -0.5 * ((PHI5 - PUB_PHI[cls]) / 0.2) ** 2
    ll = prior[None, :, None] - 0.5 * (((L[:, :, :, shown] - y[shown]) / noise) ** 2).sum(axis=3)
    w = np.exp(ll - ll.max())
    return w.sum(axis=(0, 2)) / w.sum()


def blind(lnc, R, virt, ks=(5, 10, 20, 50), repeats_=20, seed=0, Zs=None):
    """virt: positions of the best fit and of the posterior draws in lnc (member 0 is the published set)."""
    rng = np.random.default_rng(seed)
    Z, y = features_c(R), R.meoh_out.to_numpy()
    rows = []
    for k in ks:
        for rep in range(repeats_):
            shown = rng.choice(len(R), k, replace=False)
            hidden = np.setdiff1d(np.arange(len(R)), shown)
            for name, pred in learners_at(lnc, R, Z, shown, virt, Zs).items():
                rows.append(dict(k=k, rep=rep, learner=name, all=float(np.mean(100 * np.abs(pred[hidden] / y[hidden] - 1)))))
    return pd.DataFrame(rows)


class _Sol:
    def __init__(self, x, jac):
        self.x, self.jac = x, jac


def regions(lnc, R, Zs=None):
    Z, y, virt = features(R), R.meoh_out.to_numpy(), list(range(2, lnc.shape[0]))
    hide = {"feeds without CO2": (R.sector == "no CO2").to_numpy(), "CO2-rich feeds": (R.sector == "CO2-rich").to_numpy(),
            "highest temperature": (R.t_c == R.t_c.max()).to_numpy(), "highest pressure": (R.p == R.p.max()).to_numpy()}
    rows = []
    for name, h in hide.items():
        P = learners_at(lnc, R, Z, np.where(~h)[0], virt, Zs)
        rows.append(dict(region=name, hidden=int(h.sum()), **{k: float(np.mean(100 * np.abs(v[h] / y[h] - 1))) for k, v in P.items()}))
    return pd.DataFrame(rows)


def main(path, out_dir, draws=32, workers=2, max_folds=None, nfev_a=14, nfev_fold=10, reps=20, ks=(5, 10, 20, 50, 100, 200),
         budget=14400.0, quiet=False):
    """Every stage writes its result and is skipped when the file is already there."""
    os.makedirs(out_dir, exist_ok=True)
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    U = classic.load(path)
    test = (U.ref_point == 0).to_numpy()
    # stage A
    if not os.path.exists(f"{out_dir}/phase7_jac.npy"):
        x, sol = fit_a(U, test, max_nfev=nfev_a)
        np.save(f"{out_dir}/phase7_map.npy", x)
        np.save(f"{out_dir}/phase7_jac.npy", sol.jac)
    x, jac = np.load(f"{out_dir}/phase7_map.npy"), np.load(f"{out_dir}/phase7_jac.npy")
    say("stage A done: all 45 energies and the zinc share fitted on our reactor")
    # V1
    store = f"{out_dir}/phase7_v1_folds.json"
    eids = list(U[test].eid.unique())[:max_folds]
    done = json.load(open(store)) if os.path.exists(store) else {}
    if any(e not in done for e in eids):
        v1(path, out_dir, workers=workers, max_nfev=nfev_fold, only=eids)
    done = json.load(open(store))
    e1 = np.concatenate([done[e]["abs_err"] for e in eids])
    say("V1 done")
    # virtual catalysts in the other reactor
    if not os.path.exists(f"{out_dir}/phase7_cubes.npy"):
        members = np.vstack([np.zeros(N_E + 1), frozen5(), x, posterior(_Sol(x, jac), draws)])
        np.save(f"{out_dir}/phase7_members.npy", members)
        C, keep = cubes(members[:, :N_E], list(PHI5), f"{out_dir}/phase7_cube_parts", workers=workers, budget=budget)
        assert keep[:3].all(), "the three reference members must integrate"
        np.save(f"{out_dir}/phase7_cubes.npy", C[keep])
        np.save(f"{out_dir}/phase7_members_used.npy", members[keep])
    members, C = np.load(f"{out_dir}/phase7_members_used.npy"), np.load(f"{out_dir}/phase7_cubes.npy")
    say(f"virtual catalysts simulated in the other reactor: {len(C) - 3} of {draws} draws kept")
    # V2
    T2, E2 = v2(path, members[2:], out_dir)
    say("V2 done")
    # V3 and 7b
    R = load_runs()
    lnc = refine(C)
    T3 = v3(lnc, R, repeats_=reps)
    T3.to_csv(f"{out_dir}/phase7_v3_raw.csv", index=False)
    G3 = T3.groupby(["k", "learner"])[["all"] + SECTORS + ["inside90"]].mean()
    G3.to_csv(f"{out_dir}/phase7_v3.csv")
    Tc, plan = curve(lnc, R, ks=ks, repeats_=reps)
    Tc.to_csv(f"{out_dir}/phase7b_raw.csv", index=False)
    Gc = Tc[Tc.choice == "random"].groupby(["k", "learner"])["all"].mean().unstack("learner")
    Gc.to_csv(f"{out_dir}/phase7b_curve.csv")
    D = regions(lnc, R)
    D.to_csv(f"{out_dir}/phase7b_regions.csv", index=False)
    say("V3, learning curve and hidden regions done")
    return dict(v1=classic.err(1 + e1 / 100, np.ones(len(e1))), v1_periods=int(len(e1)), repeats=repeats(U), v2=E2, v2_rates=T2, v3=G3,
                curve=Gc, designed=Tc[Tc.choice == "designed"], regions=D, kept=int(len(C) - 3), map=x)


def main_c(out_dir, workers=2, reps=20, ks=(5, 10, 20, 50), max_members=None, quiet=False):
    """Phase 7c: the third laboratory, with the virtual catalysts saved by phase 7 in out_dir. Resumable."""
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    assert os.path.exists(f"{out_dir}/phase7_members.npy"), "run the phase 7 notebook first: its results are needed here"
    members = np.load(f"{out_dir}/phase7_members.npy")[:max_members]
    C, keep = cubes(members[:, :N_E], list(PHI5), f"{out_dir}/phase7c_cube_parts", workers=workers, lab="c")
    assert keep[0], "the published set must integrate"
    virt = [i for i in range(2, len(keep)) if keep[i]]
    say(f"third laboratory simulated: {len(virt)} virtual catalysts kept, {int((~keep[2:]).sum())} given up")
    R = load_c()
    lnc = refine(np.where(np.isnan(C), 1.0, C))                    # given-up members stay in place and are never read
    feats = {}
    for lab, load in (("c", load_c), ("b", load_runs)):
        f = f"{out_dir}/phase7c_surface_{lab}.npy"
        if not os.path.exists(f):
            np.save(f, surface_features(load()))
        feats[lab] = np.load(f)
    say("surface state computed for both laboratories")
    T = blind(lnc, R, virt, ks=ks, repeats_=reps, Zs=feats["c"])
    T.to_csv(f"{out_dir}/phase7c_raw.csv", index=False)
    G = T.groupby(["k", "learner"])["all"].mean().unstack("learner")
    G.to_csv(f"{out_dir}/phase7c_curve.csv")
    y = R.meoh_out.to_numpy()
    as_published = C[0, int(np.argmin(np.abs(PHI5 - 0.10))), int(np.argmin(np.abs(N_GRID - 2.0))), :]
    zinc = dict(zip(PHI5.tolist(), zinc_posterior(lnc, R, np.arange(len(R)), virt).tolist()))
    out = dict(curve=G, raw=T, zinc=zinc, runs=len(R), kept=len(virt),
               as_published=float(np.mean(100 * np.abs(as_published / y - 1))))
    if os.path.exists(f"{out_dir}/phase7_cubes.npy"):
        D = regions(refine(np.load(f"{out_dir}/phase7_cubes.npy")), load_runs(), feats["b"])
        D.to_csv(f"{out_dir}/phase7c_regions_b.csv", index=False)
        out["regions_b"] = D
    say("blind test scored")
    return out


def main_d(out_dir, reps=20, ks_b=(5, 10, 20, 50, 100, 200), ks_c=(5, 10, 20, 50), quiet=False):
    """Phase 7d: one learner reading conditions and surface together. Needs the results of phases 7 and 7c in out_dir."""
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    for f in ("phase7_cubes.npy", "phase7c_surface_b.npy", "phase7c_surface_c.npy", "phase7_members.npy"):
        assert os.path.exists(f"{out_dir}/{f}"), "run the notebooks of phases 7 and 7c first: their results are needed here"
    n = len(np.load(f"{out_dir}/phase7_members.npy"))
    parts = [f"{out_dir}/phase7c_cube_parts/{i:03d}.npy" for i in range(n)]
    parts = [f for f in parts if os.path.exists(f)]
    C = np.array([np.load(f) for f in parts])
    keep = ~np.isnan(C).any(axis=(1, 2, 3))
    virt_c = [i for i in range(2, len(keep)) if keep[i]]
    Rc, Rb = load_c(), load_runs()
    out = {}
    if not os.path.exists(f"{out_dir}/phase7d_c_raw.csv"):
        languages_curve(refine(np.where(np.isnan(C), 1.0, C)), Rc, features_c(Rc), np.load(f"{out_dir}/phase7c_surface_c.npy"),
                        virt_c, ks_c, reps).to_csv(f"{out_dir}/phase7d_c_raw.csv", index=False)
    say("third laboratory done")
    lb = refine(np.load(f"{out_dir}/phase7_cubes.npy"))
    virt_b, Zb, Sb = list(range(2, lb.shape[0])), features(Rb), np.load(f"{out_dir}/phase7c_surface_b.npy")
    if not os.path.exists(f"{out_dir}/phase7d_regions_b.csv"):
        languages_regions(lb, Rb, Zb, Sb, virt_b).to_csv(f"{out_dir}/phase7d_regions_b.csv", index=False)
    say("hidden regions done")
    if not os.path.exists(f"{out_dir}/phase7d_b_raw.csv"):
        languages_curve(lb, Rb, Zb, Sb, virt_b, ks_b, reps).to_csv(f"{out_dir}/phase7d_b_raw.csv", index=False)
    say("other laboratory done")
    for lab in ("b", "c"):
        T = pd.read_csv(f"{out_dir}/phase7d_{lab}_raw.csv")
        out["curve_" + lab] = T.groupby(["k", "learner"])["all"].mean().unstack("k")
    out["regions"] = pd.read_csv(f"{out_dir}/phase7d_regions_b.csv")
    return out


def figure(curve_csv, path, title="How many runs a new catalyst needs"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    G = pd.read_csv(curve_csv).set_index("k")
    order = [("virtual catalysts + GP", "#2a78d6", "atoms + learner (ours)"), ("GP alone", "#eb6834", "learner alone (GP)"),
             ("boosting alone", "#1baf7a", "learner alone (boosting)"), ("published energies", "#eda100", "published mechanism"),
             ("virtual catalysts", "#e87ba4", "atoms alone")]
    if "virtual catalysts + GP on the surface" in G.columns:
        order.append(("virtual catalysts + GP on the surface", "#008300", "atoms + learner on the surface"))
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    for col, c, lab in order:
        ax.plot(G.index, G[col], color=c, lw=2, marker="o", ms=5, markeredgecolor="white", markeredgewidth=1, label=lab)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xticks(list(G.index)); ax.set_xticklabels([str(k) for k in G.index]); ax.minorticks_off()
    ax.set_yticks([3, 5, 10, 20, 50, 90]); ax.set_yticklabels(["3", "5", "10", "20", "50", "90"])
    ax.set_xlabel("Runs shown from the new reactor"); ax.set_ylabel("Mean error on the hidden runs (%)")
    ax.set_title(title, loc="left", fontsize=11)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.grid(alpha=0.25); ax.legend(frameon=False, fontsize=8.5, loc="lower left")
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
