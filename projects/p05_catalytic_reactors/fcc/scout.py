"""FCC Scout, catalyst selection: from the laboratory numbers of catalysts to their order in the heat-balanced unit, with a range.
Frozen on 2026-11-18, before the outcome tables of the blind file were opened (PROGRAM.md, section 10).

Laboratory numbers per catalyst-feed combination: the apparent second-order constant k (conversion/(100 - conversion) = k * C/O)
and delta coke (coke per unit of catalyst-to-oil ratio). Everything is done on log-ratios to a reference catalyst on the same feed.
Rule A (constant catalyst-to-oil): order by ln k.  Rule B (constant coke, the unit's heat balance fixes the coke it burns, so
C/O is proportional to 1 / delta coke): order by ln k - ln delta coke.  The spread of the log-ratios from feed to feed gives the range."""
import numpy as np, pandas as pd
from scipy.stats import norm, t as student
import fccsim as S, world as W


def cat_oil_response(Tr=969.0, ratios=(2.0, 4.0, 6.0, 8.0, 12.0)):
    """What the open simulator does when only the catalyst-to-oil ratio changes (found while preparing the blind test)."""
    rows = []
    for co in ratios:
        heat = 172.7 + 3.0 * (Tr - 999.0) + 0.81 * (Tr - 999.0) + 309.0 - 0.82 * (616.0 - 700.0)
        y = W.settled(np.array([Tr, 616.0, Tr + heat / (0.31 * co), 165.0, 25.0]))[0][0]
        rows.append(dict(cat_oil=co, conversion=y[0] + y[1] + y[2] + y[5], coke=y[5], gasoline=y[2]))
    return pd.DataFrame(rows)


def log_ratios(T, ref="C"):
    """T: one row per laboratory combination (catalyst, feed, k, dcoke). Log-ratios to the reference catalyst on the same feed."""
    R = T[T.catalyst == ref].set_index("feed")
    rows = []
    for _, r in T[T.catalyst != ref].iterrows():
        if r.feed in R.index:
            rows.append(dict(catalyst=r.catalyst, feed=r.feed, lk=np.log(r.k / R.loc[r.feed, "k"]), ld=np.log(r.dcoke / R.loc[r.feed, "dcoke"])))
    return pd.DataFrame(rows)


def scores(T, ref="C"):
    """Per catalyst: rule A and rule B scores relative to the reference, with a standard error from the feed-to-feed spread
    (pooled over catalysts, because some catalysts have only two feeds)."""
    L = log_ratios(T, ref); L["a"], L["b"] = L.lk, L.lk - L.ld
    g = L.groupby("catalyst")
    dof = int((g.size() - 1).sum())
    out = g[["a", "b", "lk", "ld"]].mean()
    for c in ("a", "b", "ld"):
        sd = np.sqrt(((L[c] - g[c].transform("mean")) ** 2).sum() / dof)
        out["se_" + c] = sd / np.sqrt(g.size())
    out.loc[ref] = 0.0
    out["feeds"] = g.size().reindex(out.index).fillna(0).astype(int)
    return out, dof


def pairs(sc, dof, rule="b"):
    """Every pair of catalysts: predicted order and the probability that the first is the better one."""
    cats, rows = list(sc.index), []
    for i in range(len(cats)):
        for j in range(i + 1, len(cats)):
            x, y = cats[i], cats[j]
            d = sc.loc[x, rule] - sc.loc[y, rule]; se = np.hypot(sc.loc[x, "se_" + rule], sc.loc[y, "se_" + rule])
            rows.append(dict(first=x, second=y, difference=d, probability_first_better=float(student.cdf(d / se, dof)) if se > 0 else float(d > 0)))
    return pd.DataFrame(rows)


def conversion_shift(score, se, dof, conversion_ref):
    """Second-order kinetics: logit(conversion) shifts by the score. Returns the predicted change in wt% and its 90 % range."""
    z0 = np.log(conversion_ref / (100 - conversion_ref)); q = student.ppf(0.95, dof)
    f = lambda z: 100 / (1 + np.exp(-z)) - conversion_ref
    return f(z0 + score), f(z0 + score - q * se), f(z0 + score + q * se)


def leave_one_cell(T, col, pooled=False, alphas=(0.0, 0.1, 0.3, 1.0, 3.0)):
    """Laboratory table: predict ln(col) of each combination from the others of its block. Additive (catalyst + feed), or the
    same with the two effects pulled towards zero by a strength chosen inside the remaining cells."""
    y_all = np.log(T[col].to_numpy(float)); pred = np.full(len(T), np.nan)
    def fit(tr, a):
        cats, feeds = sorted(tr.catalyst.unique()), sorted(tr.feed.unique())
        X = np.c_[[[float(r.catalyst == c) for c in cats] + [float(r.feed == f) for f in feeds] for _, r in tr.iterrows()]]
        y = np.log(tr[col].to_numpy(float)); m = y.mean()
        b = np.linalg.solve(X.T @ X + (a + 1e-8) * np.eye(X.shape[1]), X.T @ (y - m))
        return lambda r: m + sum(b[i] for i, c in enumerate(cats) if r.catalyst == c) + sum(b[len(cats) + i] for i, f in enumerate(feeds) if r.feed == f)
    for i in range(len(T)):
        tr = T.drop(T.index[i]); tr = tr[tr.block == T.iloc[i].block]
        a = 0.0
        if pooled:
            best = np.inf
            for cand in alphas:
                e = np.mean([(fit(tr.drop(tr.index[j]), cand)(tr.iloc[j]) - np.log(tr.iloc[j][col])) ** 2 for j in range(len(tr))])
                if e < best: best, a = e, cand
        pred[i] = fit(tr, a)(T.iloc[i])
    return pred, float(np.abs(pred - y_all).mean())
