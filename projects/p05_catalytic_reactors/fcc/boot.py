import numpy as np, pandas as pd, runpy, io, contextlib
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path("attack_hybrid.py")
ss, test = g["ss"], g["test"]
P = pd.concat(test[("physics", 0.0)]); rng = np.random.default_rng(0)
for cfg in [("gbr_orig", 1.0), ("gbr_stumps", 1.0), ("gp", 0.5)]:
    H = pd.concat(test[cfg]); a, b = ss.pct(P.to_numpy()), ss.pct(H.to_numpy()); n = len(a); d = []
    for _ in range(4000):
        i = rng.integers(0, n, n); d.append(np.median(b[i]) - np.median(a[i]))
    print(cfg, "median diff vs physics %.1f  90%% interval [%.1f, %.1f]  better in %d of %d experiments" % (np.median(b) - np.median(a), *np.percentile(d, [5, 95]), int((b < a).sum()), n))
print(pd.concat(test[("physics", 0.0)]).groupby(lambda e: e).size().shape, sorted(P.index)[:3])
