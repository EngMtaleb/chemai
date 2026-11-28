#!/usr/bin/env python3
"""A catalyst-activity sensor for any reactor, with its tests - the reusable part of this project.

Usage:
    python sensor_template.py TABLE.csv CONFIG.json OUT_DIR

One row of TABLE = one steady period. CONFIG names the columns:
    performance        a positive number proportional to activity at fixed conditions (rate, space-time yield, ...)
    activity_ref       the reference activity that applies to the row (laboratory test, control run); empty if none
    campaign           run / experiment / day the row belongs to (rows of one campaign are never split in a test)
    time               anything sortable
    unit               catalyst charge or reactor (optional)
    is_reference       1 on rows that are the reference measurement itself (optional; such rows are not scored)
    temperature_K      optional, enters as 1000/T
    log_conditions     positive variables that enter as logarithms (partial pressures, flows, ...)
    linear_conditions  variables that enter as they are
    offset_terms       variables added with coefficient 1 (e.g. the logarithm of a known driving force)
    activity_true      only for synthetic data: the true activity

Model:  ln(performance) = ln(activity) + offset(unit) + b0 + bT * 1000/T + sum b_i ln(x_i) + ...
Sensor: activity = performance / exp(model at activity 1).
Rules R1-R4 and what is printed: PROGRAM.md, "Phase 7, cut down".
"""
import json
import os
import sys
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import LinearRegression

warnings.filterwarnings("ignore")
KINDS = ["physics", "boosting", "hybrid"]


def ape(est, ref):
    return 100 * np.abs(np.asarray(est, float) / np.asarray(ref, float) - 1)


def sortable(col):
    """Numbers stay numbers, dates become dates, anything else keeps the order of the table."""
    num = pd.to_numeric(col, errors="coerce")
    if num.notna().all():
        return num.to_numpy()
    try:
        t = pd.to_datetime(col, errors="coerce")
    except Exception:
        t = pd.Series(pd.NaT, index=col.index)
    return t.to_numpy() if t.notna().all() else np.arange(len(col))


def prepare(df, cfg):
    """Returns the working table: y, features X_*, offs, unit, campaign, time, ref, is_ref and (if given) truth."""
    D = pd.DataFrame(index=df.index)
    D["campaign"] = df[cfg["campaign"]].astype(str)
    D["unit"] = df[cfg["unit"]].astype(str) if cfg.get("unit") else "all"
    D["time"] = sortable(df[cfg["time"]]) if cfg.get("time") else np.arange(len(df))
    D["perf"] = pd.to_numeric(df[cfg["performance"]], errors="coerce")
    D["ref"] = pd.to_numeric(df[cfg["activity_ref"]], errors="coerce")
    D["is_ref"] = pd.to_numeric(df[cfg["is_reference"]], errors="coerce").fillna(0).astype(int) if cfg.get("is_reference") else 0
    if cfg.get("activity_true"):
        D["truth"] = pd.to_numeric(df[cfg["activity_true"]], errors="coerce")
    feats = []
    if cfg.get("temperature_K"):
        D["X_inv_T"] = 1000.0 / pd.to_numeric(df[cfg["temperature_K"]], errors="coerce")
        feats.append("X_inv_T")
    for c in cfg.get("log_conditions", []):
        v = pd.to_numeric(df[c], errors="coerce")
        D["X_ln_" + c] = np.log(v.where(v > 0))
        feats.append("X_ln_" + c)
    for c in cfg.get("linear_conditions", []):
        D["X_" + c] = pd.to_numeric(df[c], errors="coerce")
        feats.append("X_" + c)
    D["offs"] = sum(pd.to_numeric(df[c], errors="coerce") for c in cfg.get("offset_terms", [])) if cfg.get("offset_terms") else 0.0
    n0 = len(D)
    D = D[(D.perf > 0) & D[feats].notna().all(axis=1) & np.isfinite(D.offs)].copy()
    D["ln_perf"] = np.log(D.perf)
    return D.reset_index(drop=True), feats, n0 - len(D)


class Model:
    """ln(performance / activity) = g(conditions) + offset of the unit."""

    def __init__(self, kind, feats):
        self.kind, self.feats = kind, feats

    def _fit_g(self, D, y):
        X = D[self.feats].to_numpy()
        if self.kind == "boosting":
            self.m = GradientBoostingRegressor(n_estimators=300, max_depth=3, learning_rate=0.05, subsample=0.8, random_state=0).fit(X, y)
            return
        self.lin = LinearRegression().fit(X, y)
        if self.kind == "hybrid":
            self.m = GradientBoostingRegressor(n_estimators=200, max_depth=2, learning_rate=0.05, subsample=0.8, random_state=0).fit(X, y - self.lin.predict(X))

    def g(self, D):
        X = D[self.feats].to_numpy()
        out = self.m.predict(X) if self.kind == "boosting" else self.lin.predict(X)
        if self.kind == "hybrid":
            out = out + self.m.predict(X)
        return out + D.offs.to_numpy()

    def fit(self, D):
        y = (D.ln_perf - np.log(D.ref) - D.offs).to_numpy()
        off = np.zeros(len(D))
        for _ in range(3):
            self._fit_g(D, y - off)
            res = pd.Series(D.ln_perf.to_numpy() - np.log(D.ref.to_numpy()) - self.g(D), index=D.index)
            self.offset = res.groupby(D.unit).mean().to_dict()
            off = D.unit.map(self.offset).to_numpy()
        return self

    def activity(self, D, unit_offset=None):
        o = D.unit.map(self.offset).to_numpy() if unit_offset is None else unit_offset
        return np.exp(D.ln_perf.to_numpy() - self.g(D) - o)


def per_campaign(R, col):
    """Geometric mean of the estimates of a campaign, on rows that are not the reference itself."""
    N = R[R.is_ref == 0]
    g = N.groupby("campaign")
    return pd.DataFrame(dict(unit=g.unit.first(), n=g.size(), ref=g.ref.mean(), est=np.exp(g[col].apply(lambda s: np.log(s).mean()))))


def leave_one_campaign_out(L, feats, kinds=KINDS):
    rows = []
    for c in L.campaign.unique():
        tr, te = L[L.campaign != c], L[L.campaign == c]
        if te.unit.iloc[0] not in set(tr.unit):
            continue
        rec = te.copy()
        for k in kinds:
            rec["est_" + k] = Model(k, feats).fit(tr).activity(te)
        mu, sd = tr[feats].mean(), tr[feats].std().replace(0, 1)
        a, b = ((tr[feats] - mu) / sd).to_numpy(), ((te[feats] - mu) / sd).to_numpy()
        dd = np.sqrt(((a[:, None, :] - a[None, :, :]) ** 2).sum(-1))
        other = tr.campaign.to_numpy()[:, None] != tr.campaign.to_numpy()[None, :]
        rec["nn_dist"] = np.sqrt(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1)).min(1)
        rec["nn_limit"] = np.percentile(np.where(other, dd, np.inf).min(1), 95)
        rows.append(rec)
    return pd.concat(rows, ignore_index=True)


def run(df, cfg, out_dir=None, quiet=False):
    D, feats, dropped = prepare(df, cfg)
    L = D[D.ref.notna() & (D.ref > 0)].reset_index(drop=True)
    say = (lambda *a: None) if quiet else print
    report = dict(rows=len(D), rows_dropped=dropped, rows_with_reference=len(L), campaigns=int(L.campaign.nunique()), units=int(L.unit.nunique()))
    say("rows: %d usable (%d dropped: non-positive performance or missing condition) | with a reference: %d | campaigns: %d | units: %d"
        % (len(D), dropped, len(L), report["campaigns"], report["units"]))
    warn = []
    if report["campaigns"] < 15:
        warn.append("fewer than 15 campaigns with a reference: every number below is rough")
    if report["units"] < 2:
        warn.append("a single unit: the new-unit test (R4) cannot be run")
    for f in feats:
        if L[f].std() < 0.02 * max(abs(L[f].mean()), 1e-9) and L[f].std() < 0.02:
            warn.append("condition %s hardly moves: its effect cannot be learned from this table" % f[2:])
    # ---- A) leave one campaign out ------------------------------------------------------------------------------
    R = leave_one_campaign_out(L, feats)
    table, X = [], {}
    for k in KINDS:
        X[k] = per_campaign(R, "est_" + k)
        e = ape(X[k].est, X[k].ref)
        table.append(dict(method=k, campaigns=len(e), median_error=np.median(e), mean_error=e.mean(), worst=e.max(), within_10=int((e <= 10).sum())))
    S = X["physics"].copy()
    first_time = L.groupby("campaign").time.min()
    order = S.assign(t=first_time.reindex(S.index)).sort_values(["unit", "t"])
    S["hold_previous"] = order.groupby("unit").ref.shift(1).reindex(S.index)
    S["mean_of_others"] = [(S.ref.sum() - r) / (len(S) - 1) for r in S.ref]
    for b in ("hold_previous", "mean_of_others"):
        v = S.dropna(subset=[b])
        e = ape(v[b], v.ref)
        table.append(dict(method="simple rule: " + b, campaigns=len(e), median_error=np.median(e), mean_error=e.mean(), worst=e.max(), within_10=int((e <= 10).sum())))
    T1 = pd.DataFrame(table)
    say("\nA) activity of a campaign the model never saw (error against the reference, %)")
    say(T1.round(2).to_string(index=False))
    # same campaigns for the comparison with the simple rule
    v = S.dropna(subset=["hold_previous"])
    r1_sensor, r1_hold = ape(v.est, v.ref).mean(), ape(v.hold_previous, v.ref).mean()
    phys = T1[T1.method == "physics"].mean_error.iloc[0]
    # ---- B) a unit never seen, one reference measurement ----------------------------------------------------------
    T2, new_unit = None, {}
    if report["units"] >= 2:
        rows = []
        for u in sorted(L.unit.unique()):
            tr, te = L[L.unit != u], L[L.unit == u].sort_values("time")
            cal = te[te.is_ref == 1].head(1) if (te.is_ref == 1).any() else te.head(1)
            rest = te[(te.campaign != cal.campaign.iloc[0]) & (te.is_ref == 0)]
            if len(rest) < 3:
                continue
            for k in KINDS:
                m = Model(k, feats).fit(tr)
                o = float(cal.ln_perf.iloc[0] - np.log(cal.ref.iloc[0]) - m.g(cal)[0])
                Rr = rest.assign(est=m.activity(rest, unit_offset=o))
                e = ape(per_campaign(Rr, "est").est, per_campaign(Rr, "est").ref)
                rows.append(dict(unit=u, method=k, campaigns=len(e), median_error=np.median(e), mean_error=e.mean(), worst=e.max()))
        if rows:
            T2 = pd.DataFrame(rows)
            say("\nB) a unit never seen, calibrated on its first reference measurement only (%)")
            say(T2.round(2).to_string(index=False))
            new_unit = T2.groupby("method").mean_error.max().to_dict()
    # ---- C) 90 % range of the physical form (inner loop) ------------------------------------------------------------
    P = X["physics"]
    lo, hi = [], []
    for c in P.index:
        inner = per_campaign(leave_one_campaign_out(L[L.campaign != c], feats, ["physics"]), "est_physics")
        q = np.quantile(np.abs(np.log(inner.est / inner.ref)), min(1.0, 0.9 * (1 + 1 / len(inner))))
        lo.append(P.est[c] * np.exp(-q)); hi.append(P.est[c] * np.exp(q))
    P = P.assign(lo90=lo, hi90=hi)
    P["covered"] = (P.ref >= P.lo90) & (P.ref <= P.hi90)
    cover, n = P.covered.mean(), len(P)
    tol = 2 * np.sqrt(0.9 * 0.1 / n)
    say("\nC) 90 %% range: covers %d of %d campaigns (%.0f %%); median half-width %.0f %%" % (P.covered.sum(), n, 100 * cover, 100 * np.median(P.hi90 / P.est - 1)))
    # ---- D) envelope ----------------------------------------------------------------------------------------------------
    Rn = R[R.is_ref == 0].assign(outside=lambda d: d.nn_dist > d.nn_limit)
    e_all = ape(Rn.est_physics, Rn.ref)
    say("D) envelope: %d of %d periods are far from every training period; error inside %.1f %%, outside %s"
        % (Rn.outside.sum(), len(Rn), e_all[~Rn.outside].mean(), ("%.1f %%" % e_all[Rn.outside].mean()) if Rn.outside.any() else "-"))
    # ---- E) against the truth, synthetic data only ------------------------------------------------------------------------
    truth = None
    if "truth" in R:
        later = R[(R.is_ref == 0)]
        truth = dict(sensor_vs_truth=float(ape(later.est_physics, later.truth).mean()), reference_vs_truth=float(ape(later.ref, later.truth).mean()),
                     hybrid_vs_truth=float(ape(later.est_hybrid, later.truth).mean()), periods=int(len(later)))
        say("\nE) against the TRUE activity (synthetic data), %d periods: sensor %.2f %% | the campaign's reference held %.2f %% | hybrid %.2f %%"
            % (truth["periods"], truth["sensor_vs_truth"], truth["reference_vs_truth"], truth["hybrid_vs_truth"]))
    # ---- verdicts -----------------------------------------------------------------------------------------------------------
    best_ml = T1[T1.method.isin(["boosting", "hybrid"])].sort_values("mean_error").iloc[0]
    ml_ok = best_ml.mean_error <= 0.9 * phys and (not new_unit or new_unit.get(best_ml.method, np.inf) <= new_unit.get("physics", np.inf))
    verdict = {
        "R1 sensor beats holding the last reference": "%s (%.1f %% against %.1f %% on %d campaigns)" % ("YES" if r1_sensor < r1_hold else "NO", r1_sensor, r1_hold, len(v)),
        "R2 machine learning adds to the physical form": "%s (%s %.1f %% against physics %.1f %%)" % ("YES" if ml_ok else "NO", best_ml.method, best_ml.mean_error, phys),
        "R3 the 90 % range covers what it says": "%s (%.0f %%, accepted between %.0f and %.0f %%)" % ("YES" if abs(cover - 0.9) <= tol else "NO", 100 * cover, 100 * (0.9 - tol), min(100, 100 * (0.9 + tol))),
        "R4 carries to a new unit after one reference": ("%s (%.1f %% against %.1f %% on units seen)" % ("YES" if new_unit["physics"] <= 1.5 * phys else "NO", new_unit["physics"], phys)) if new_unit else "not testable (one unit, or too few campaigns per unit)",
    }
    say("\nVERDICTS")
    for k, val in verdict.items():
        say("  %-48s %s" % (k + ":", val))
    for w in warn:
        say("  WARNING: " + w)
    lin = Model("physics", feats).fit(L)
    coef = dict(zip([f[2:] for f in feats], np.round(lin.lin.coef_, 3)))
    say("\nfitted physical form on all rows:", coef, "| unit offsets:", {k: round(v_, 3) for k, v_ in lin.offset.items()})
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
        T1.to_csv(os.path.join(out_dir, "template_scores.csv"), index=False)
        P.to_csv(os.path.join(out_dir, "template_campaigns.csv"))
        R.to_csv(os.path.join(out_dir, "template_periods.csv"), index=False)
        json.dump(dict(report=report, verdict=verdict, warnings=warn, coefficients={k: float(x) for k, x in coef.items()}, truth=truth), open(os.path.join(out_dir, "template_report.json"), "w"), indent=1)
    return dict(scores=T1, new_unit=T2, campaigns=P, periods=R, verdict=verdict, warnings=warn, truth=truth, report=report)


def figure(result, path):
    """Estimated against reference activity per campaign, with the 90 % range and a +-10 % band."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    P = result["campaigns"]
    colors = ["#2a78d6", "#eb6834", "#1baf7a", "#9b9a95"]
    fig, ax = plt.subplots(figsize=(5.6, 5.2), facecolor="#fcfcfb")
    ax.set_facecolor("#fcfcfb")
    lim = [0.9 * min(P.ref.min(), P.est.min()), 1.1 * max(P.ref.max(), P.est.max())]
    ax.plot(lim, lim, color="#52514e", lw=1)
    ax.fill_between(lim, [0.9 * v for v in lim], [1.1 * v for v in lim], color="#e6e5e1", lw=0, label="within 10 %")
    for i, (u, g) in enumerate(P.groupby("unit")):
        ax.errorbar(g.ref, g.est, yerr=[g.est - g.lo90, g.hi90 - g.est], fmt="o", ms=5, lw=0.8, color=colors[i % 4], ecolor=colors[i % 4], alpha=0.9,
                    label="unit %s" % u if P.unit.nunique() > 1 else "campaigns")
    ax.set_xlim(lim); ax.set_ylim(lim)
    ax.set_xlabel("Reference activity"); ax.set_ylabel("Sensor, campaign never seen (bar: 90 % range)")
    ax.set_title("Activity read without a reference measurement", fontsize=10.5, loc="left")
    ax.grid(color="#e6e5e1", lw=0.8); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(frameon=False, loc="upper left")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)
    return path


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    figure(run(pd.read_csv(sys.argv[1]), json.load(open(sys.argv[2])), sys.argv[3]), os.path.join(sys.argv[3], "template_parity.png"))
