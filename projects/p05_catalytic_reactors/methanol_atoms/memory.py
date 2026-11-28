"""Project 8, phase 11: does the catalyst remember the gas it has seen?

    python memory.py
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest, spearmanr

HERE = os.path.dirname(os.path.abspath(__file__))
LATE_MIN, NEED_MIN, NEED_POINTS = 25.0, 15.0, 8


def load():
    D = pd.read_csv(f"{HERE}/data/model_table.csv", parse_dates=["t0", "t1"]).sort_values(["eid", "t0"]).reset_index(drop=True)
    G = pd.read_csv(f"{HERE}/data/outlet_methanol.csv", parse_dates=["t"])
    G = G[(G.y_meoh > 0) & (G.f_no_inlet == 0) & (G.f_neg_y == 0) & (G.f_ysum_low == 0)]
    return D, {e: g.sort_values("t") for e, g in G.groupby("eid")}


def late_drift(g, t0, t1, late=LATE_MIN):
    """Slope of ln(outlet methanol) from `late` minutes after t0 to t1, in % per hour, with its standard error."""
    w = g[(g.t >= t0 + pd.Timedelta(minutes=late)) & (g.t <= t1)]
    if len(w) < NEED_POINTS or (w.t.iloc[-1] - w.t.iloc[0]).total_seconds() < NEED_MIN * 60:
        return np.nan, np.nan, len(w)
    h = (w.t - w.t.iloc[0]).dt.total_seconds().to_numpy() / 3600
    y = np.log(w.y_meoh.to_numpy())
    A = np.column_stack([h, np.ones(len(h))])
    b, res = np.linalg.lstsq(A, y, rcond=None)[:2]
    se = np.sqrt(float(res[0]) / (len(h) - 2) / np.sum((h - h.mean()) ** 2)) if len(res) else np.nan
    return 100 * b[0], 100 * se, len(w)


def periods():
    D, G = load()
    out = [late_drift(G[r.eid], r.t0, r.t1) if r.eid in G else (np.nan, np.nan, 0) for r in D.itertuples()]
    D["drift"], D["drift_se"], D["n_late"] = zip(*out)
    D["x1"] = np.log(D.p_co_bar.clip(lower=1e-3) / D.p_co2_bar.clip(lower=1e-3))
    D["ln_meoh"] = np.log(D.p_meoh_bar.clip(lower=1e-6))
    for c in ("x1", "ln_meoh", "t_reactor_c", "p_bar", "flow_nl_min", "t1"):
        D["prev_" + c] = D.groupby("eid")[c].shift(1)
    D["gap_min"] = (D.t0 - D.prev_t1).dt.total_seconds() / 60
    D["d_x1"], D["d_ln_meoh"] = D.x1 - D.prev_x1, D.ln_meoh - D.prev_ln_meoh
    D["pair"] = D.prev_x1.notna() & (D.gap_min <= 60)
    D["comp_only"] = D.pair & ((D.t_reactor_c - D.prev_t_reactor_c).abs() <= 1.0) & ((D.p_bar - D.prev_p_bar).abs() <= 0.3) \
        & (np.log(D.flow_nl_min / D.prev_flow_nl_min).abs() <= 0.03)
    return D


def partial_spearman(a, b, c):
    r = lambda v: pd.Series(v).rank().to_numpy()
    ra, rb, rc = r(a), r(b), r(c)
    res = lambda u: u - np.polyval(np.polyfit(rc, u, 1), rc)
    return float(np.corrcoef(res(ra), res(rb))[0, 1])


def m1_m2(D):
    P = D[D.comp_only & D.drift.notna()]
    big = P[P.d_x1.abs() >= 0.5]
    same = int((np.sign(big.drift) == np.sign(big.d_x1)).sum())
    rho = spearmanr(P.drift, P.d_x1)
    return dict(pairs=int(D.pair.sum()), comp_only=int(D.comp_only.sum()), with_drift=len(P), big=len(big), same_sign=same,
                share=same / max(len(big), 1), p_value=float(binomtest(same, len(big), 0.5, alternative="greater").pvalue) if len(big) else np.nan,
                rho=float(rho.statistic), rho_p=float(rho.pvalue), rho_partial=partial_spearman(P.drift, P.d_x1, P.d_ln_meoh),
                rho_level=float(spearmanr(P.drift, P.d_ln_meoh).statistic))


def transitions(D):
    T = pd.read_csv(f"{HERE}/data/transitions.csv")
    C = D[D.ref_point == 1]
    last = C.sort_values("t0").groupby("eid").tail(1).set_index("eid")
    T["jump"] = 100 * np.log(T.a_next / T.a_last)
    T["drift_last"] = T.eid_from.map(last.drift)
    T["last_segment"] = T.eid_from.map(last.segment_id)
    return T, last


def m3(D):
    T, _ = transitions(D)
    V = T[T.drift_last.notna()]
    rises = T[T.jump > 100 * np.log(1.02)]
    rho = spearmanr(V.jump, V.drift_last)
    return dict(transitions=len(T), with_drift=len(V), rho=float(rho.statistic), rho_p=float(rho.pvalue), rises=len(rises),
                rises_with_drift=int(rises.drift_last.notna().sum()), rises_after_rising=int((rises.drift_last >= 1.0).sum()),
                falls_after_rising=int(((T.jump <= 100 * np.log(1.02)) & (T.drift_last >= 1.0)).sum()))


# ----------------------------------------------------------------------- one relaxation model
def chains(D):
    """Runs of consecutive periods linked by composition-only switches, as lists of row positions."""
    out, cur = [], []
    for i, r in enumerate(D.itertuples()):
        if cur and r.comp_only and D.eid.iloc[cur[-1]] == r.eid:
            cur.append(i)
        else:
            if len(cur) > 1:
                out.append(cur)
            cur = [i]
    if len(cur) > 1:
        out.append(cur)
    return out


def states(D, chain, tau):
    """State at the start of each period, at the start of its late window and at its end (settled at the chain's start)."""
    s = D.x1.iloc[chain[0]]
    rows = []
    for i in chain:
        r = D.iloc[i]
        dur = (r.t1 - r.t0).total_seconds() / 3600
        gap = max(r.gap_min, 0) / 60 if i != chain[0] else 0.0
        at = lambda h, s0=s: r.x1 + (s0 - r.x1) * np.exp(-(gap + h) / tau)        # the gas switches at the start of the gap
        rows.append((i, at(0.0), at(LATE_MIN / 60), at(dur), at(dur / 2), dur))
        s = at(dur)
    return rows


def design(D, ch, tau):
    """Predicted late drift per unit gain (% per hour) for every period after the first of each chain."""
    idx, z = [], []
    for c in ch:
        for i, s0, s_late, s_end, s_mid, dur in states(D, c, tau)[1:]:
            idx.append(i)
            z.append(100 * (s_end - s_late) / (dur - LATE_MIN / 60))
    return np.array(idx), np.array(z)


TAUS = np.exp(np.linspace(np.log(0.1), np.log(30), 40))


def fit_relax(D, ch):
    best = None
    for tau in TAUS:
        idx, z = design(D, ch, tau)
        y = D.drift.to_numpy()[idx]
        ok = np.isfinite(y)
        A = np.column_stack([z[ok], np.ones(ok.sum())])
        b = np.linalg.lstsq(A, y[ok], rcond=None)[0]
        sse = float(np.sum((A @ b - y[ok]) ** 2))
        if best is None or sse < best[0]:
            best = (sse, tau, b[0], b[1])
    return dict(tau_h=best[1], gain=best[2], offset=best[3])


def m4(D):
    ch = chains(D)
    full = fit_relax(D, ch)
    y_all, p_all = [], []
    for e in sorted({D.eid.iloc[c[0]] for c in ch}):
        tr = [c for c in ch if D.eid.iloc[c[0]] != e]
        te = [c for c in ch if D.eid.iloc[c[0]] == e]
        f = fit_relax(D, tr)
        idx, z = design(D, te, f["tau_h"])
        y = D.drift.to_numpy()[idx]
        ok = np.isfinite(y)
        y_all += list(y[ok]); p_all += list(f["gain"] * z[ok] + f["offset"])
    y_all, p_all = np.array(y_all), np.array(p_all)
    r2 = 1 - np.sum((y_all - p_all) ** 2) / np.sum((y_all - y_all.mean()) ** 2)
    return dict(chains=len(ch), periods=len(y_all), r2_left_out=float(r2), rank_corr=float(spearmanr(y_all, p_all).statistic), **full), (y_all, p_all)


def m5(D, model):
    """Each last control run read back to its settled value with the relaxation model, then 'hold the last control run'."""
    T, last = transitions(D)
    pos = {s: i for i, s in enumerate(D.segment_id)}
    corr = {}
    for c in chains(D):
        for i, s0, s_late, s_end, s_mid, dur in states(D, c, model["tau_h"]):
            corr[D.segment_id.iloc[i]] = model["gain"] * (s_mid - D.x1.iloc[i])       # ln(rate / settled rate) at mid-period
    T["correction"] = T.last_segment.map(corr).fillna(0.0)
    T["jump_corrected"] = T.jump + 100 * T.correction
    lim = 100 * np.log(1.02)
    return dict(median_hold=float(T.jump.abs().median()), median_hold_corrected=float(T.jump_corrected.abs().median()),
                corrected_runs=int((T.correction != 0).sum()), rises=int((T.jump > lim).sum()), rises_corrected=int((T.jump_corrected > lim).sum()),
                over10=int((T.jump.abs() > 100 * np.log(1.10)).sum()), over10_corrected=int((T.jump_corrected.abs() > 100 * np.log(1.10)).sum())), T


def diagnostics(D):
    """Follow-up looks declared as such (made after the rule was scored)."""
    D = D.copy()
    D["prev_feed"] = D.groupby("eid").feed_type.shift(1)
    P = D[D.comp_only & D.drift.notna()]
    mix = P[(P.feed_type == "co_and_co2") & (P.prev_feed == "co_and_co2")]
    big = mix[mix.d_x1.abs() >= 0.5]
    same = int((np.sign(big.drift) == np.sign(big.d_x1)).sum())
    single = P[(P.feed_type != "co_and_co2") | (P.prev_feed != "co_and_co2")]
    _, G = load()
    rows = []
    for r in D[D.comp_only & (D.dur_min >= 120)].itertuples():
        row = dict(period=r.segment_id, minutes=r.dur_min, change=r.d_x1)
        for a_, b_ in ((25, 60), (60, 120), (120, 400)):
            w = G[r.eid][(G[r.eid].t >= r.t0 + pd.Timedelta(minutes=a_)) & (G[r.eid].t <= min(r.t1, r.t0 + pd.Timedelta(minutes=b_)))]
            if len(w) >= NEED_POINTS:
                h = (w.t - w.t.iloc[0]).dt.total_seconds().to_numpy() / 3600
                row[f"{a_}-{b_} min"] = 100 * np.polyfit(h, np.log(w.y_meoh.to_numpy()), 1)[0]
        rows.append(row)
    C = D[(D.ref_point == 1) & D.drift.notna()]
    return dict(mixed_pairs=len(mix), mixed_big=len(big), mixed_same=same,
                mixed_p=float(binomtest(same, len(big), 0.5, alternative="greater").pvalue),
                mixed_rho=float(spearmanr(mix.drift, mix.d_x1).statistic), per_unit=float((big.drift / big.d_x1).median()),
                single_pairs=len(single), single_falling=int((single.drift < 0).sum()),
                single_median={k: float(v) for k, v in single.groupby("feed_type").drift.median().items()},
                windows=pd.DataFrame(rows), control_runs=len(C), control_rising=int((C.drift >= 1).sum()),
                control_median=float(C.drift.median()))


def figure(path, eid="MeOH_024"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    D = periods()
    D["prev_feed"] = D.groupby("eid").feed_type.shift(1)
    _, G = load()
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.4, 4.2), gridspec_kw=dict(width_ratios=[1.25, 1]))
    g, E = G[eid], D[D.eid == eid]
    h = (g.t - E.t0.iloc[0]).dt.total_seconds() / 3600
    ax.plot(h, 100 * g.y_meoh, color="#2a78d6", lw=2)
    for r in E.itertuples():
        a_, b_ = (r.t0 - E.t0.iloc[0]).total_seconds() / 3600, (r.t1 - E.t0.iloc[0]).total_seconds() / 3600
        ax.axvline(a_, color="#9aa5b1", lw=1, ls=":")
        ax.text((a_ + b_) / 2, 0.03, f"CO/CO2 = {r.p_co_bar / r.p_co2_bar:.1f}\nlate drift {r.drift:+.1f} %/h", transform=ax.get_xaxis_transform(),
                ha="center", va="bottom", fontsize=8.5, color="#3d4650")
    ax.set_xlim(0, float(h.max())); ax.set_ylim(0, None)
    ax.set_xlabel("Hours since the start of the experiment"); ax.set_ylabel("Methanol at the outlet (% v/v)")
    ax.set_title("One experiment, same temperature and pressure, feed switched twice", loc="left", fontsize=10.5)
    P = D[D.comp_only & D.drift.notna()]
    mix = (P.feed_type == "co_and_co2") & (P.prev_feed == "co_and_co2")
    bx.axhline(0, color="#9aa5b1", lw=1); bx.axvline(0, color="#9aa5b1", lw=1)
    bx.scatter(P.d_x1[mix], P.drift[mix], s=46, color="#2a78d6", edgecolor="white", linewidth=1, label="CO + CO2 before and after", zorder=3)
    bx.scatter(P.d_x1[~mix], P.drift[~mix], s=46, color="#eb6834", marker="s", edgecolor="white", linewidth=1,
               label="a single-carbon feed involved", zorder=3)
    bx.set_xlabel("Change of ln(CO/CO2) at the switch"); bx.set_ylabel("Late drift of methanol (% per hour)")
    bx.set_title("Every composition-only switch", loc="left", fontsize=10.5)
    bx.legend(frameon=False, fontsize=8.5, loc="lower left")
    for a_ in (ax, bx):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
        a_.grid(alpha=0.25)
    fig.tight_layout(); fig.savefig(path, dpi=160)
    return path


def main():
    D = periods()
    res = dict(table=D, m12=m1_m2(D), m3=m3(D))
    res["m4"], res["left_out"] = m4(D)
    res["m5"], res["transitions"] = m5(D, res["m4"])
    res["diagnostics"] = diagnostics(D)
    return res


if __name__ == "__main__":
    r = main()
    for k in ("m12", "m3", "m4", "m5"):
        print(k, {a: (round(b, 3) if isinstance(b, float) else b) for a, b in r[k].items()})
