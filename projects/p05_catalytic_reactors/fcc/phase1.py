"""Phase 1: the Python model against the public data set (rules F1-F3 of PROGRAM.md)."""
import os, sys, time
import numpy as np, pandas as pd
import fccsim as S

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = S.YP + ["P1", "P2"]


def run(name="NOC_varyingFeedFlow_outputs.csv", out_dir=os.path.join(HERE, "out"), chunk=500, limit=None, budget=240.0):
    """Drive the model with the feed flow, ambient and feed temperature of a public file; resumable in chunks."""
    D = pd.read_csv(os.path.join(HERE, "data", name), header=None)
    n = len(D) if limit is None else min(limit, len(D))
    tag = name.split("_")[1]
    part = os.path.join(out_dir, f"phase1_sim_{tag}.npz")
    Y, x, done = np.zeros((0, len(COLS))), S.X0.copy(), 0
    if os.path.exists(part):
        z = np.load(part); Y, x, done = z["Y"], z["x"], int(z["done"])
    t0 = time.time()
    while done < n and time.time() - t0 < budget:
        m = min(chunk, n - done)
        sl = slice(done, done + m)
        y, x = S.simulate(m, feed=D[1].to_numpy()[sl], tatm=D[2].to_numpy()[sl], t1=D[3].to_numpy()[sl], x0=x)
        Y, done = np.vstack([Y, y]), done + m
        np.savez(part, Y=Y, x=x, done=done)
    return D.iloc[:done], pd.DataFrame(Y, columns=COLS), done >= n


def compare(D, sim, skip=0):
    rows = []
    for i, nm in enumerate(S.DATA_COLS):
        if nm in ("time", "F3", "Tatm", "T1") or nm not in sim: continue
        a, b = D.iloc[skip:, i].to_numpy(), sim[nm].to_numpy()[skip:]
        varies = a.std() > 1e-4 * abs(a.mean())
        rows.append(dict(signal=nm, column=i + 1, mean=a.mean(), cv_pct=100 * a.std() / abs(a.mean()),
                         corr=np.corrcoef(a, b)[0, 1] if varies and b.std() > 0 else np.nan,
                         mad_pct=100 * np.mean(np.abs(a - b)) / abs(a.mean()), varies=varies))
    return pd.DataFrame(rows)


CASES = {"base": {}, "riser 10 F hotter": dict(sprt=979.0), "heavier feed (API 22)": dict(api=22.0), "catalyst 20 % less active": dict(cat=dict(activity=0.8)),
         "catalyst makes 30 % more coke": dict(cat=dict(coke=1.3)), "catalyst decays 1.5 times faster": dict(cat=dict(decay_beta=1.5 * 470.259556216469))}


def responses(hours=24.0):
    """Settled plant after one change at a time (a check that the port behaves like a unit, not part of the rule)."""
    rows = []
    for name, k in CASES.items():
        u, d = S.U0.copy(), S.DIST0.copy()
        u[14], d[1] = k.get("sprt", u[14]), k.get("api", d[1])
        x, yp, drift = S.settle(hours, dist=d, u=u, cat=S.Catalyst(**k.get("cat", {})))
        y = dict(zip(S.YP, yp))
        rows.append(dict(case=name, **S.yields(yp, u[0]), coke_on_spent=100 * y["Csc"], coke_on_regenerated=100 * y["Crgc"],
                         catalyst_to_oil=y["Frgc"] / 60 / u[0], air=y["Fair_lb"], flue_o2=y["O2_pct"], drift=drift))
    return pd.DataFrame(rows).set_index("case")


def figure(D, sim, path):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    show = [("Frgc", "Regenerated catalyst flow, lb/min"), ("Fair_lb", "Air to regenerator, lb/s"), ("CO_ppm", "CO in flue gas, ppm"),
            ("AWGC", "Wet gas compressor current, A  (needs the fractionator)")]
    day = D[0].to_numpy() / 1440.0
    fig, ax = plt.subplots(2, 2, figsize=(11, 6.2), sharex=True)
    for a, (nm, title) in zip(ax.ravel(), show):
        col = S.DATA_COLS.index("Fair" if nm == "Fair_lb" else nm)
        pub = D.iloc[:, col].to_numpy() * (29.0 if nm == "Fair_lb" else 1.0)
        a.plot(day, pub, color="#2a78d6", lw=3.0, alpha=0.55, label="public data set (Matlab model)")
        a.plot(day, sim[nm].to_numpy(), color="#eb6834", lw=1.0, label="our Python port")
        a.set_title(title, fontsize=10, loc="left", color="#0b0b0b")
        a.grid(alpha=0.25); a.spines[["top", "right"]].set_visible(False); a.tick_params(labelsize=8, colors="#52514e")
    for a in ax[1]: a.set_xlabel("day", fontsize=9, color="#52514e")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.suptitle("Phase 1: the Python port driven by the same feed flow and ambient temperature as the public 7-day file", fontsize=11, x=0.01, ha="left")
    fig.legend(h, l, fontsize=8.5, frameon=False, loc="upper right", ncol=2, bbox_to_anchor=(0.995, 0.955))
    fig.tight_layout(rect=(0, 0, 1, 0.95)); fig.savefig(path, dpi=150); plt.close(fig)


def main(out_dir=os.path.join(HERE, "out"), limit=None):
    os.makedirs(out_dir, exist_ok=True)
    d, yp = S.fcc(S.X0, S.DIST0, S.U0, Flpg=S.FLPG0)
    phys = np.r_[np.arange(19), np.arange(25, 37)]
    f1 = float((100 * 60 * np.abs(d[phys]) / np.abs(S.X0[phys])).max())
    D0 = pd.read_csv(os.path.join(HERE, "data", "NOC_varyingFeedFlow_outputs.csv"), header=None)
    mine = dict(zip(S.YP, yp)); mine.update(P1=S.X0[18], P2=S.X0[7])
    f2 = pd.Series({n: 100 * abs(mine[n] / D0.iloc[0, i] - 1) for i, n in enumerate(S.DATA_COLS) if n in mine})
    complete = False
    while not complete:
        D, sim, complete = run(out_dir=out_dir, limit=limit, budget=1e9)
    T = compare(D, sim)
    v = T[T.varies]
    ok = (v["corr"] >= 0.9) & (v["mad_pct"] <= 1.0)
    T.to_csv(os.path.join(out_dir, "phase1_compare.csv"), index=False)
    R = responses()
    R.to_csv(os.path.join(out_dir, "phase1_responses.csv"))
    fig = os.path.join(out_dir, "fig1_port_against_public_data.png")
    figure(D, sim, fig)
    return dict(f1=f1, f2=f2, table=T, minutes=len(sim), met=int(ok.sum()), varying=len(v), failed=list(v.signal[~ok]), responses=R, figure=fig)


if __name__ == "__main__":
    r = main(limit=int(sys.argv[1]) if len(sys.argv) > 1 else None)
    print("F1 largest drift, % per minute:", round(r["f1"], 5))
    print("F2 signals:", len(r["f2"]), "| largest difference %:", round(r["f2"].max(), 4))
    print("F3 minutes:", r["minutes"], "|", r["met"], "of", r["varying"], "| not met:", r["failed"])
    print(r["table"].round(4).to_string(index=False))
    print(r["responses"].round(3).to_string())
