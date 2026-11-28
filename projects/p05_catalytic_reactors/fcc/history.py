"""Project 9, phase 2, task A: simulated operating histories of the unit with a drifting and changing catalyst."""
import os, time
import numpy as np, pandas as pd
from scipy.integrate import solve_ivp
import fccsim as S

SIGNALS = ["F3", "Tatm", "T1", "Fair_lb", "T3", "T2", "Tr", "Treg", "Tcyc", "dTcyc", "CO_ppm", "O2_pct", "V6", "V7", "V3", "V1", "V2", "splev",
           "F5", "F7", "Fsg", "ACAB", "P2"]
# measurement noise (assumed): absolute sd, or relative sd where marked
NOISE = {"F3": ("rel", 0.005), "Tatm": ("abs", 0.5), "T1": ("abs", 0.5), "Fair_lb": ("rel", 0.005), "T3": ("abs", 2.0), "T2": ("abs", 0.5),
         "Tr": ("abs", 0.5), "Treg": ("abs", 0.5), "Tcyc": ("abs", 0.5), "CO_ppm": ("rel", 0.01), "O2_pct": ("mix", (0.02, 0.002)),
         "V6": ("abs", 0.1), "V7": ("abs", 0.1), "V3": ("abs", 0.1), "V1": ("abs", 0.1), "V2": ("abs", 0.1), "splev": ("rel", 0.005),
         "F5": ("rel", 0.005), "F7": ("rel", 0.005), "Fsg": ("rel", 0.005), "ACAB": ("rel", 0.005), "P2": ("abs", 0.05)}
COKE_FLOOR = -0.03                                                   # below about -5 % coke-making the simulated regenerator loses its fire
LAB_SD = 0.01                                                        # wt%, laboratory error on coke on regenerated catalyst


def _steps(rng, nb, per_day, mean_days, lo, hi, start):
    """Piecewise-constant series: a new value from (lo, hi) after a random hold of about mean_days."""
    v, out, left = start, np.zeros(nb), 0
    for i in range(nb):
        if left <= 0 and i > 0:
            v = rng.uniform(lo, hi); left = int(rng.uniform(0.5, 1.5) * mean_days * per_day)
        elif i == 0:
            left = int(rng.uniform(0.5, 1.5) * mean_days * per_day)
        out[i] = v; left -= 1
    return out


def plan(seed, days=45, block=15, change_window=(33.0, 38.0), more_coke=(0.06, 0.16)):
    """What happens to the unit in every block of `block` minutes."""
    rng = np.random.default_rng(seed)
    per_day = 24 * 60 // block
    nb = days * per_day
    t = (np.arange(nb) + 0.5) / per_day
    f3 = np.zeros(nb); ta = np.zeros(nb); t1 = np.zeros(nb)
    a, b, c = 165.0, 0.0, 460.9
    for i in range(nb):
        a += 0.02 * (165.0 - a) + rng.normal(0, 0.25)
        b += 0.05 * (0.0 - b) + rng.normal(0, 0.3)
        c += 0.05 * (460.9 - c) + rng.normal(0, 0.15)
        f3[i], ta[i], t1[i] = np.clip(a, 158, 172), 77.0 + 6.0 * np.sin(2 * np.pi * (t[i] - 0.4)) + b, c
    api = _steps(rng, nb, per_day, 2.0, 23.5, 26.5, 25.0)
    sprt = _steps(rng, nb, per_day, 3.0, 963.0, 975.0, 969.0)
    sprgt = _steps(rng, nb, per_day, 4.0, 1242.0, 1258.0, 1250.0)
    spph = _steps(rng, nb, per_day, 5.0, 606.0, 626.0, 616.0)
    day_walk = np.cumsum(rng.normal(0, 0.01, (days + 1, 2)), axis=0)
    d_c = rng.uniform(*change_window)
    more = rng.random() < 0.5                                                                          # ln coke-making, ln activity of the new catalyst
    target = np.array([rng.uniform(*more_coke) if more else -rng.uniform(0.02, 0.05), rng.uniform(-0.10, 0.10)])
    mix = np.where(t > d_c, 1.0 - np.exp(-(t - d_c) / 1.5), 0.0)                                          # inventory replaced gradually
    ln_coke = np.maximum(np.interp(t, np.arange(days + 1), day_walk[:, 0]) + mix * target[0], COKE_FLOOR)
    ln_act = np.interp(t, np.arange(days + 1), day_walk[:, 1]) + mix * target[1]
    return pd.DataFrame(dict(day=t, F3=f3, Tatm=ta, T1=t1, API=api, SPRT=sprt, SPRGT=sprgt, SPPH=spph, ln_coke=ln_coke, ln_activity=ln_act)), d_c


def unit_factors(unit_seed, sd=0.2):
    """Hidden combustion factors of a unit: multipliers of the three rate constants of the regenerator."""
    return tuple(np.exp(np.random.default_rng(50_000 + unit_seed).normal(0, sd, 3)))


def run(seed, out_dir, days=45, block=15, sample=5, budget=1e9, unit=False, **plan_kw):
    """Simulate one history; resumable (state and rows are saved every simulated day). unit=True: the unit has its own
    hidden combustion factors."""
    path = os.path.join(out_dir, f"phase2_history_v2_{seed}_{days}d.npz" if not unit else f"phase3b_history_u{seed}_{days}d.npz")
    regen = unit_factors(seed) if unit else (1.0, 1.0, 1.0)
    P, d_c = plan(seed, days, block, **plan_kw)
    lf = S.lpg_factor0()
    rows, x, done = [], S.X0.copy(), 0
    if os.path.exists(path):
        z = np.load(path); rows, x, done = list(z["rows"]), z["x"], int(z["done"])
    per_day, t0 = 24 * 60 // block, time.time()
    marks = np.arange(sample, block + 1, sample) * 60.0
    while done < len(P) and time.time() - t0 < budget:
        p = P.iloc[done]
        u, d = S.U0.copy(), S.DIST0.copy()
        u[0], u[9], u[12], u[14] = p.F3, p.SPPH, p.SPRGT, p.SPRT
        d[0], d[1], d[2] = p.Tatm, p.API, p.T1
        cat = S.Catalyst(activity=np.exp(p.ln_activity), coke=np.exp(p.ln_coke))
        try:
            sol = solve_ivp(lambda t, y: S.fcc(y, d, u, cat=cat, lpg_factor=lf, regen=regen)[0], (0, block * 60.0), x, method="BDF", rtol=1e-6, atol=1e-9, t_eval=marks)
            lost = sol.y.shape[1] < len(marks) or abs(sol.y[10, -1] - p.SPRGT) > 40.0
        except (ZeroDivisionError, FloatingPointError, ValueError):
            lost = True
        if lost:                                                     # the regenerator can no longer hold its temperature: the history ends here
            np.savez(path, rows=np.array(rows), x=x, done=len(P)); done = len(P); break
        for j in range(len(marks)):
            yp = S.fcc(sol.y[:, j], d, u, cat=cat, lpg_factor=lf, regen=regen)[1]
            rows.append(np.r_[(done * block + marks[j] / 60.0) / 1440.0, p.F3, p.Tatm, p.T1, p.API, p.ln_coke, p.ln_activity, yp, sol.y[7, j]])
        x, done = sol.y[:, -1], done + 1
        if done % per_day == 0 or done == len(P):
            np.savez(path, rows=np.array(rows), x=x, done=done)
    H = pd.DataFrame(np.array(rows), columns=["day", "F3", "Tatm", "T1", "API", "ln_coke", "ln_activity"] + S.YP + ["P2"])
    H["coke_regen"] = 100 * H["Crgc"]; H["coke_spent"] = 100 * H["Csc"]
    return H, d_c, done >= len(P)


def measured(H, seed, redraw=0):
    """The routinely measured signals with noise, and the daily laboratory sample of coke on regenerated catalyst."""
    rng = np.random.default_rng(10_000 + seed + 1000 * redraw)
    M = pd.DataFrame({"day": H.day})
    for s in SIGNALS:
        if s == "dTcyc": continue
        kind, v = NOISE[s]
        e = rng.normal(size=len(H))
        M[s] = H[s] * (1 + v * e) if kind == "rel" else H[s] + v * e if kind == "abs" else H[s] * (1 + v[0] * e) + v[1] * rng.normal(size=len(H))
    M["dTcyc"] = M["Tcyc"] - M["Treg"]
    M = M[["day"] + SIGNALS]
    step = H.day.iloc[1] - H.day.iloc[0]
    lab_at = np.flatnonzero(np.abs((H.day.to_numpy() % 1.0) - 8.0 / 24.0) < step / 2)                  # 08:00 every day
    lab = pd.DataFrame(dict(row=lab_at, day=H.day.to_numpy()[lab_at], value=H.coke_regen.to_numpy()[lab_at] + rng.normal(0, LAB_SD, len(lab_at))))
    return M, lab
