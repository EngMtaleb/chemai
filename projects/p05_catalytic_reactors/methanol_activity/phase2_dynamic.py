#!/usr/bin/env python3
"""Phase 2: a dynamic model of the reactor and of the catalyst state, scored on whole experiments.

Usage:
    python phase2_dynamic.py CLEAN_DIR [--only name,name]

Protocol and rule: PROGRAM.md, "Phase 2 - protocol". In short: five folds by experiment; kinetics and
dynamic parameters fitted on the training experiments; inputs are the inlet log only; activity of an
experiment comes from its control run. Scored: methanol over nitrogen at every usable GC sample.

Results are cached per variant in CLEAN_DIR/phase2_cache (an interrupted run resumes).
Writes phase2_scores.csv, phase2_experiments.csv and phase2_samples.csv.
"""
import importlib.util
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from numba import njit
from scipy.optimize import least_squares, minimize

warnings.filterwarnings("ignore")
HERE = os.path.dirname(os.path.abspath(__file__))


def load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod      # so that compiled functions can be reloaded from the cache
    spec.loader.exec_module(mod)
    return mod


p1 = load("phase1_rate_models")
seg = load("segment_steady")
ss = p1.ss
DT_S = 10.0
N_FOLDS = 5
MODES = {"mixing": 0, "lag_log": 1, "lag_linear": 2, "lag_two_way": 3, "two_states": 4, "drift": 5}
VARIANTS = ["steady", "mixing", "lag_log", "lag_linear", "lag_two_way", "two_states", "drift", "mixing_refit",
            "drift_refit", "neural"]


# ---- the simulator ----------------------------------------------------------------------------------
@njit(cache=True)
def simulate(mode, nco, nco2, nh2, nn2, temp_k, p_bar, a0, y0, vol_m3, mcat_kg, kin, dyn, dt_h):
    """Explicit Euler with sub-steps. Returns methanol fraction, nitrogen fraction and ln(activity) per grid step.
    kin = [c0, cT, order_CO, order_CO2, order_H2];  dyn = [volume factor, tau1_h, tau2_h, weight].
    Mode 5 (drift): dyn = [volume factor, b0, b1, b2] and  d ln(activity)/dt = b0 + b1 ln(pCO/pCO2) + b2 (1000/T - 1.99)."""
    n = len(temp_k)
    ym, yn, la = np.empty(n), np.empty(n), np.empty(n)
    lna = np.log(a0)
    y = y0.copy()                                   # CO, CO2, H2, N2, CH3OH
    veff, tau1, tau2, w = dyn[0], dyn[1], dyn[2], dyn[3]
    p0 = p_bar[0]
    comp = (kin[2] * np.log(max(y[0] * p0, 1e-3)) + kin[3] * np.log(max(y[1] * p0, 1e-3))
            + kin[4] * np.log(max(y[2] * p0, 1e-3)))
    z1, z2, zl = comp, comp, np.exp(comp)
    for i in range(n):
        t, p = temp_k[i], p_bar[i]
        ng = p * 1e5 * vol_m3 * veff / (8.314 * t)
        fin = nco[i] + nco2[i] + nh2[i] + nn2[i]
        sub = max(1, int(np.ceil(dt_h / (0.2 * ng / max(fin, 1e-6)))))
        h = dt_h / sub
        keq = 10.0 ** (5139.0 / t - 12.621)
        for _ in range(sub):
            pco, pco2, ph2, pm = max(y[0] * p, 1e-3), max(y[1] * p, 1e-3), max(y[2] * p, 1e-3), y[4] * p
            comp = kin[2] * np.log(pco) + kin[3] * np.log(pco2) + kin[4] * np.log(ph2)
            eq = min(max(1.0 - pm / (pco * ph2 * ph2) / keq, 0.05), 1.0)
            if mode == 5:
                lna += h * (dyn[1] + dyn[2] * np.log(pco / pco2) + dyn[3] * (1000.0 / t - 1.99))
            base = np.exp(lna + kin[0] + kin[1] * 1000.0 / t) * eq
            if mode == 0 or mode == 5:
                r = base * np.exp(comp)
            elif mode == 1:
                z1 += h / tau1 * (comp - z1)
                r = base * np.exp(z1)
            elif mode == 2:
                zl += h / tau1 * (np.exp(comp) - zl)
                r = base * zl
            elif mode == 3:
                z1 += h / (tau1 if comp > z1 else tau2) * (comp - z1)
                r = base * np.exp(z1)
            else:
                z1 += h / tau1 * (comp - z1)
                z2 += h / tau2 * (comp - z2)
                r = base * np.exp((1 - w) * z1 + w * z2)
            rr = mcat_kg * r
            fout = fin - 2.0 * rr
            y[0] += h * (nco[i] - fout * y[0] - rr) / ng
            y[1] += h * (nco2[i] - fout * y[1]) / ng
            y[2] += h * (nh2[i] - fout * y[2] - 2.0 * rr) / ng
            y[3] += h * (nn2[i] - fout * y[3]) / ng
            y[4] += h * (-fout * y[4] + rr) / ng
            for k in range(5):
                if y[k] < 0.0:
                    y[k] = 0.0
        ym[i], yn[i], la[i] = y[4], y[3], lna
    return ym, yn, la


# ---- data ----------------------------------------------------------------------------------------------
def build_blocks(clean_dir, timeline=None):
    """One record per (experiment, block): inlet on a 10-s grid and the GC samples that fall in it.
    timeline: optional replacement for activity_timeline.csv (used by the external benchmark)."""
    E = pd.read_csv(os.path.join(clean_dir, "experiments.csv"))
    T = pd.read_csv(os.path.join(clean_dir, "activity_timeline.csv"), parse_dates=["t0", "t1"]) if timeline is None else timeline
    S = pd.read_csv(os.path.join(clean_dir, "steady_segments.csv"))
    gc = pd.read_csv(os.path.join(clean_dir, "outlet_gc_clean.csv"), parse_dates=["t"])
    gc = gc[(gc.t_quality == "ok") & (gc.f_no_inlet == 0) & (gc.f_ysum_low == 0)]
    cols = ["n_co_mol_h", "n_co2_mol_h", "n_h2_mol_h", "n_n2_mol_h", "p_bar", "t_reactor_c", "flow_nl_min", "x_co", "x_co2"]
    inl = pd.read_parquet(os.path.join(clean_dir, "inlet_clean.parquet"), columns=["eid", "t", "block"] + cols)
    mass = S.groupby("charge").catalyst_mass_g_used.first().to_dict()
    vol = E.groupby("charge").gas_volume_ml.first().to_dict()
    charge = E.set_index("eid").charge.to_dict()
    blocks = []
    for e, a in inl[inl.eid.isin(T.eid.unique())].groupby("eid"):
        ctl = T[T.eid == e].sort_values("t1")
        whole = a.set_index("t")[cols].resample("10s").mean()
        # forced periodic interval, as in segment_steady
        best = None
        for sig, amp in (("flow_nl_min", 0.4), ("n_co_mol_h", 0.2), ("n_co2_mol_h", 0.05), ("n_h2_mol_h", 0.4),
                         ("x_co", 0.02), ("x_co2", 0.01)):
            c = seg.regular_cycles(whole[sig], amp)
            if c and (best is None or c["n_cycles"] > best["n_cycles"]):
                best = c
        per = best if best and best["n_cycles"] >= 4 else None
        for b, ab in a.groupby("block"):
            g = ab.set_index("t")[cols].resample("10s").mean().interpolate(limit=6).dropna()
            if len(g) < 30:
                continue
            s = gc[(gc.eid == e) & (gc.block == b) & (gc.t >= g.index[0]) & (gc.t <= g.index[-1])].sort_values("t")
            if len(s) == 0:
                continue
            idx = np.clip(np.searchsorted(g.index.values, s.t.values), 0, len(g) - 1)
            a_first, t_anchor = float(ctl.activity.iloc[0]), ctl.t1.iloc[0]
            ysum = s[["y_co", "y_co2", "y_h2", "y_n2", "y_meoh"]].sum(axis=1)
            in_ctl = np.zeros(len(s), bool)
            for r in ctl.itertuples():
                in_ctl |= ((s.t >= r.t0) & (s.t <= r.t1)).to_numpy()
            in_per = ((s.t >= per["t_first"]) & (s.t <= per["t_last"])).to_numpy() if per else np.zeros(len(s), bool)
            feed_ok = (g.x_co.to_numpy()[idx] > 0.002) & (g.x_co2.to_numpy()[idx] > 0.002)
            # what is in the reactor at the first log line is what the GC shows, not what is being fed
            r0 = s.iloc[0]
            y0 = np.array([r0.y_co, r0.y_co2, r0.y_h2, r0.y_n2, r0.y_meoh]) / ysum.iloc[0]
            first_scored = 1
            g = g.iloc[idx[0]:]
            idx = idx - idx[0]
            scored = feed_ok & (s.y_meoh.to_numpy() >= 0.001)
            scored[:first_scored] = False
            blocks.append(dict(
                eid=e, block=int(b), charge=charge[e], mcat=mass[charge[e]] / 1000, vol=vol[charge[e]] * 1e-6,
                nco=g.n_co_mol_h.to_numpy(), nco2=g.n_co2_mol_h.to_numpy(), nh2=g.n_h2_mol_h.to_numpy(),
                nn2=g.n_n2_mol_h.to_numpy(), temp=g.t_reactor_c.to_numpy() + 273.15, p=g.p_bar.to_numpy(), a0=a_first,
                anchor=int(np.searchsorted(g.index.values, np.datetime64(t_anchor))) if g.index[0] <= t_anchor <= g.index[-1] else -1,
                y0=y0.astype(float), idx=idx, t=s.t.to_numpy(), ratio=(s.y_meoh / s.y_n2).to_numpy(),
                scored=scored, control=in_ctl, periodic=in_per, nn2_at=g.n_n2_mol_h.to_numpy()[idx]))
    return blocks, T


def folds_of(T):
    first = T[T.order_in_experiment == 1].sort_values("t1")
    out = {}
    for c, g in first.groupby("charge"):
        for i, e in enumerate(g.eid):
            out[e] = i % N_FOLDS
    return out


def kinetics(U_train):
    m = p1.WithChargeOffset("power_law").fit(U_train)
    lin = m.g.m
    return np.array([lin.intercept_, lin.coef_[0], lin.coef_[1], lin.coef_[2], lin.coef_[3]]), dict(m.offset)


def run(blocks, mode, kin, off, dyn):
    """Simulated methanol/nitrogen ratio at the GC samples of every block.
    With the drift model the activity path is shifted so that it equals the control-run value at the control run."""
    out = [None] * len(blocks)
    by_exp = {}
    for i, b in enumerate(blocks):
        by_exp.setdefault(b["eid"], []).append(i)
    for e, ids in by_exp.items():
        shift = 0.0
        for attempt in range(2 if mode == 5 else 1):
            lna, at_anchor = np.log(blocks[ids[0]]["a0"]) + shift, None
            for i in ids:                                # blocks in time order; activity carried over a pause
                b = blocks[i]
                k = kin.copy()
                k[0] += off.get(b["charge"], np.mean(list(off.values())))
                ym, yn, la = simulate(mode, b["nco"], b["nco2"], b["nh2"], b["nn2"], b["temp"], b["p"], np.exp(lna),
                                      b["y0"], b["vol"], b["mcat"], k, dyn, DT_S / 3600)
                out[i] = ym[b["idx"]] / np.maximum(yn[b["idx"]], 1e-9)
                if b["anchor"] >= 0:
                    at_anchor = la[min(b["anchor"], len(la) - 1)]
                lna = la[-1]
            if mode == 5 and at_anchor is not None:
                shift += np.log(blocks[ids[0]]["a0"]) - at_anchor
    return out


def residuals(blocks, sims, equal_weight=True):
    res = []
    per_exp = {}
    for b, s in zip(blocks, sims):
        m = b["scored"]
        per_exp.setdefault(b["eid"], []).append(np.log(np.maximum(s[m], 1e-9) / b["ratio"][m]))
    for e, parts in per_exp.items():
        r = np.concatenate(parts)
        if len(r):
            res.append(r / np.sqrt(len(r)) if equal_weight else r)
    return np.concatenate(res)


# dynamic parameters are searched in log space; column order = [volume factor, tau1, tau2, weight]
def unpack(mode, th):
    if mode == 5:
        return np.array([np.exp(th[0]), th[1], th[2], th[3]])
    dyn = np.array([np.exp(th[0]), 8 / 60, 90 / 60, 0.3])
    if mode >= 1:
        dyn[1] = np.exp(th[1])
    if mode >= 3:
        dyn[2] = np.exp(th[2])
    if mode == 4:
        dyn[3] = 1 / (1 + np.exp(-th[3]))
    return dyn


START = {0: [np.log(1.5)], 1: [np.log(1.5), np.log(8 / 60)], 2: [np.log(1.5), np.log(8 / 60)],
         3: [np.log(1.5), np.log(8 / 60), np.log(8 / 60)], 4: [np.log(1.5), np.log(5 / 60), np.log(2.0), -1.0],
         5: [np.log(1.5), 0.0, 0.0, 0.0]}


def fit_dynamic(blocks, mode, kin, off):
    def cost(th):
        if abs(th[0]) > 2.3 or any(abs(v) > (0.5 if mode == 5 else 6) for v in th[1:]):
            return 1e3
        r = residuals(blocks, run(blocks, mode, kin, off, unpack(mode, th)))
        return float(np.sum(r ** 2))
    simplex = None
    if mode == 5:                                     # drift rates are small numbers: start with small steps
        x0 = np.array(START[5]); simplex = np.vstack([x0] + [x0 + np.eye(4)[i] * (0.1 if i == 0 else 0.02) for i in range(4)])
    f = minimize(cost, START[mode], method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-7, maxiter=600, initial_simplex=simplex))
    return unpack(mode, f.x)


def fit_refit(blocks, mode, kin, off, dyn):
    """Kinetic parameters, charge offsets and dynamic parameters fitted together on whole trajectories."""
    charges = sorted(off)
    th_dyn = [np.log(dyn[0])] + ([dyn[1], dyn[2], dyn[3]] if mode == 5 else [])

    def split(th):
        k = np.array(th[:5])
        o = {c: th[5 + i] for i, c in enumerate(charges)}
        return k, o, unpack(mode, th[5 + len(charges):])

    def fun(th):
        k, o, d = split(th)
        return residuals(blocks, run(blocks, mode, k, o, d))
    x0 = list(kin) + [off[c] for c in charges] + th_dyn
    f = least_squares(fun, x0, loss="soft_l1", f_scale=0.05, max_nfev=60, diff_step=1e-3,
                      x_scale=[1, 1, 0.2, 0.2, 0.2] + [1] * len(charges) + [1] + ([0.02] * 3 if mode == 5 else []))
    return split(f.x)


# ---- the neural variant: relaxation speed given by a small network ----------------------------------------
def neural_fit_predict(train, test, kin, off, veff):
    import torch
    torch.manual_seed(0)
    step = 6                                            # 60-s steps

    def pack(blocks, limit_h=None):
        T = max(len(b["temp"]) for b in blocks) // step
        if limit_h:
            T = min(T, int(limit_h * 3600 / (DT_S * step)))
        B = len(blocks)
        arr = {k: np.zeros((B, T)) for k in ("nco", "nco2", "nh2", "nn2", "temp", "p")}
        valid = np.zeros((B, T), bool)
        for i, b in enumerate(blocks):
            n = min(len(b["temp"]) // step, T)
            for k in arr:
                arr[k][i, :n] = b[k][:n * step].reshape(n, step).mean(1)
                arr[k][i, n:] = arr[k][i, n - 1] if n else 1.0
            valid[i, :n] = True
        t = {k: torch.tensor(v, dtype=torch.float32) for k, v in arr.items()}
        t["act"] = torch.tensor([b["a0"] for b in blocks], dtype=torch.float32)
        y0 = torch.tensor(np.stack([b["y0"] for b in blocks]), dtype=torch.float32)
        c0 = torch.tensor([kin[0] + off.get(b["charge"], np.mean(list(off.values()))) for b in blocks], dtype=torch.float32)
        vol = torch.tensor([b["vol"] for b in blocks], dtype=torch.float32)
        mc = torch.tensor([b["mcat"] for b in blocks], dtype=torch.float32)
        rows, cols_, meas, wts, eids = [], [], [], [], []
        for i, b in enumerate(blocks):
            m = b["scored"] & (b["idx"] // step < T)
            rows += [i] * int(m.sum()); cols_ += list(b["idx"][m] // step); meas += list(b["ratio"][m])
            eids += [b["eid"]] * int(m.sum())
        cnt = pd.Series(eids).value_counts()
        wts = [1.0 / cnt[e] for e in eids]
        return t, y0, c0, vol, mc, T, (torch.tensor(rows), torch.tensor(cols_), torch.tensor(meas, dtype=torch.float32),
                                       torch.tensor(wts, dtype=torch.float32))

    net = torch.nn.Sequential(torch.nn.Linear(3, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
    with torch.no_grad():
        net[2].weight.mul_(0.1); net[2].bias.fill_(0.5)
    kk = torch.tensor(kin, dtype=torch.float32)
    h = DT_S * step / 3600

    def forward(t, y0, c0, vol, mc, T):
        y = y0.clone()
        p = t["p"][:, 0]
        comp = (kk[2] * torch.log((y[:, 0] * p).clamp(min=1e-3)) + kk[3] * torch.log((y[:, 1] * p).clamp(min=1e-3))
                + kk[4] * torch.log((y[:, 2] * p).clamp(min=1e-3)))
        z = comp
        outs = []
        for i in range(T):
            tk, p = t["temp"][:, i], t["p"][:, i]
            ng = p * 1e5 * vol * veff / (8.314 * tk)
            pco, pco2, ph2 = (y[:, 0] * p).clamp(min=1e-3), (y[:, 1] * p).clamp(min=1e-3), (y[:, 2] * p).clamp(min=1e-3)
            comp = kk[2] * torch.log(pco) + kk[3] * torch.log(pco2) + kk[4] * torch.log(ph2)
            keq = 10.0 ** (5139.0 / tk - 12.621)
            eq = (1.0 - y[:, 4] * p / (pco * ph2 * ph2) / keq).clamp(0.05, 1.0)
            feat = torch.stack([(comp - z).clamp(-3, 3), 1000.0 / tk - 1.99, torch.log(pco / pco2).clamp(-4, 4) / 2], 1)
            speed = torch.nn.functional.softplus(net(feat)[:, 0]) * 6.0          # 1/h, always positive
            z = z + (h * speed).clamp(max=1.0) * (comp - z)
            rr = mc * t["act"] * torch.exp(c0 + kk[1] * 1000.0 / tk + z) * eq
            fin = t["nco"][:, i] + t["nco2"][:, i] + t["nh2"][:, i] + t["nn2"][:, i]
            fout = fin - 2 * rr
            a = (h / ng).clamp(max=0.5 / fin.clamp(min=1e-6))                    # keeps the explicit step stable
            y = torch.stack([y[:, 0] + a * (t["nco"][:, i] - fout * y[:, 0] - rr),
                             y[:, 1] + a * (t["nco2"][:, i] - fout * y[:, 1]),
                             y[:, 2] + a * (t["nh2"][:, i] - fout * y[:, 2] - 2 * rr),
                             y[:, 3] + a * (t["nn2"][:, i] - fout * y[:, 3]),
                             y[:, 4] + a * (-fout * y[:, 4] + rr)], 1).clamp(min=0)
            outs.append(y[:, 4] / y[:, 3].clamp(min=1e-9))
        return torch.stack(outs, 1)

    tr = pack(train, limit_h=8)
    opt = torch.optim.Adam(net.parameters(), lr=0.02)
    for _ in range(80):
        opt.zero_grad()
        sim = forward(*tr[:6])
        r, c, meas, w = tr[6]
        loss = (w * (torch.log(sim[r, c].clamp(min=1e-9)) - torch.log(meas)) ** 2).sum()
        loss.backward()
        opt.step()
    with torch.no_grad():
        te = pack(test)
        sim = forward(*te[:6]).numpy()
    out = []
    for i, b in enumerate(test):
        j = np.clip(b["idx"] // step, 0, sim.shape[1] - 1)
        out.append(sim[i, j])
    return out


# ---- scoring ----------------------------------------------------------------------------------------------------
def collect(blocks, sims, fold):
    rows = []
    for b, s in zip(blocks, sims):
        rows.append(pd.DataFrame(dict(eid=b["eid"], fold=fold, t=b["t"], measured=b["ratio"], simulated=s,
                                      scored=b["scored"], control=b["control"], periodic=b["periodic"],
                                      nn2=b["nn2_at"])))
    return pd.concat(rows, ignore_index=True)


def score(P):
    S = P[P.scored]
    ape = 100 * (S.simulated / S.measured - 1).abs()
    per_e = ape.groupby(S.eid).mean()
    out = dict(n_samples=len(S), n_experiments=S.eid.nunique(), mape_pooled=ape.mean(), median_ape=ape.median(),
               mape_per_experiment=per_e.mean())
    F = S[S.periodic]
    g = F.groupby("eid")
    fpo = 100 * ((g.apply(lambda x: (x.simulated * x.nn2).mean()) / g.apply(lambda x: (x.measured * x.nn2).mean())) - 1).abs()
    out.update(n_periodic=len(fpo), periodic_avg_err_mean=fpo.mean(), periodic_avg_err_median=fpo.median(),
               periodic_avg_err_worst=fpo.max())
    lg = np.log(S.simulated / S.measured)
    sens_p = ss.pct(lg[S.periodic].groupby(S.eid[S.periodic]).mean())
    sens_a = ss.pct(lg[~S.control].groupby(S.eid[~S.control]).mean())
    out.update(sensor_periodic_median=np.median(sens_p), sensor_periodic_mean=sens_p.mean(),
               n_sensor_all=len(sens_a), sensor_all_median=np.median(sens_a), sensor_all_mean=sens_a.mean())
    return out


def main(clean_dir, only=None):
    blocks, T = build_blocks(clean_dir)
    fold = folds_of(T)
    D = ss.prepare(pd.read_csv(os.path.join(clean_dir, "model_table.csv"), parse_dates=["t0", "t1"]))
    L = D[D.activity.notna()]
    U = L[(L.settled == 1) & (L.feed_type == "co_and_co2")].reset_index(drop=True)
    cache = os.path.join(clean_dir, "phase2_cache")
    os.makedirs(cache, exist_ok=True)
    print("blocks: %d from %d experiments | scored samples: %d | periodic experiments: %d"
          % (len(blocks), len({b["eid"] for b in blocks}), sum(int(b["scored"].sum()) for b in blocks),
             len({b["eid"] for b in blocks if b["periodic"].any()})), flush=True)

    rows, params = [], {}
    for v in VARIANTS:
        if only and v not in only:
            continue
        path = os.path.join(cache, v + ".pkl")
        if os.path.exists(path):
            P, par = pd.read_pickle(path)
        else:
            parts, par = [], []
            for k in range(N_FOLDS):
                tr = [b for b in blocks if fold[b["eid"]] != k]
                te = [b for b in blocks if fold[b["eid"]] == k]
                kin, off = kinetics(U[U.eid.map(fold) != k])
                if v == "steady":
                    dyn = np.array([0.02, 1.0, 1.0, 0.0]); sims = run(te, 0, kin, off, dyn)
                elif v in MODES:
                    dyn = fit_dynamic(tr, MODES[v], kin, off); sims = run(te, MODES[v], kin, off, dyn)
                elif v in ("mixing_refit", "drift_refit"):
                    mode = 0 if v == "mixing_refit" else 5
                    dyn0 = fit_dynamic(tr, mode, kin, off)
                    kin, off, dyn = fit_refit(tr, mode, kin, off, dyn0); sims = run(te, mode, kin, off, dyn)
                else:
                    dyn = fit_dynamic(tr, 0, kin, off); sims = neural_fit_predict(tr, te, kin, off, float(dyn[0]))
                parts.append(collect(te, sims, k))
                par.append([float(x) for x in dyn] + [float(x) for x in kin])
            P = pd.concat(parts, ignore_index=True)
            pd.to_pickle((P, par), path)
        params[v] = par
        rows.append(dict(variant=v, **score(P)))
        P.assign(variant=v).to_pickle(os.path.join(cache, v + "_samples.pkl"))
        print("done: %-12s MAPE pooled %.2f | per experiment %.2f | periodic average %.2f" %
              (v, rows[-1]["mape_pooled"], rows[-1]["mape_per_experiment"], rows[-1]["periodic_avg_err_mean"]), flush=True)

    R = pd.DataFrame(rows)
    if "mixing" in set(R.variant):
        ref = R[R.variant == "mixing"].iloc[0]
        R["passes_rule"] = ((R.mape_pooled <= 0.9 * ref.mape_pooled)
                            & (R.periodic_avg_err_mean <= 0.9 * ref.periodic_avg_err_mean)
                            & ~R.variant.isin(["steady", "mixing"]))
    R.to_csv(os.path.join(clean_dir, "phase2_scores.csv"), index=False)
    pd.set_option("display.width", 260)
    print(R.round(2).to_string(index=False))
    for v, par in params.items():
        d = np.array(par)[:, :4]
        if v.startswith("drift"):
            print("%-12s volume factor %.2f | drift per hour: b0 %+.4f, b1 (CO/CO2) %+.4f, b2 (1000/T) %+.4f  (median over folds)"
                  % (v, np.median(d[:, 0]), np.median(d[:, 1]), np.median(d[:, 2]), np.median(d[:, 3])))
        else:
            print("%-12s volume factor %.2f | tau1 %.1f min | tau2 %.1f min | weight %.2f  (median over folds)"
                  % (v, np.median(d[:, 0]), 60 * np.median(d[:, 1]), 60 * np.median(d[:, 2]), np.median(d[:, 3])))


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[3].split(",") if len(sys.argv) > 3 and sys.argv[2] == "--only" else None)
