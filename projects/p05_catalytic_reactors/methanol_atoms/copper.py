"""Project 8, phase 4: the universal atomic model supplies the effect of zinc on the adsorbed species.

The published microkinetic model carries each intermediate twice: on a copper step, site (a), and
on a zinc-decorated copper step, site (b). The difference between the two is what zinc does to that
species. Here a 2026 universal atomic model (UMA) computes the same difference on Cu(211) and on
Cu(211) with the step row replaced by Zn, and the result is put back into the reactor model.

    zinc effect of X = [E(slab_Zn + X) - E(slab_Zn)] - [E(slab_Cu + X) - E(slab_Cu)]

No gas-phase energy enters. `adsorb.py` is the placement and relaxation code of project 6.
"""
import json
import os
import time

import numpy as np
import pandas as pd

import adsorb as A
import classic
import micro

VERSION = "2026-11-16c"
EV = 96.485                                   # kJ/mol per eV
SPECIES = ["CO", "H2CO", "H3CO", "HCOO", "HCOOH", "H2COOH", "COOH"]
VARIANTS = {"Cu": 0, "Zn3": 3, "Zn1": 1}     # step atoms replaced by Zn, of the three in the cell
REACH = 2.8                                   # angstrom: the binding atom counts as "at the step" if this close

# Starting geometries (angstrom), binding atom(s) first and at height zero. Only a start: every
# placement is relaxed, and a result counts only if the bonds of the adsorbate are unchanged.
A.ADS.update({
    "CO": A._ads("CO", [(0, 0, 0), (0, 0, 1.15)], "atom", 1.9, (0,)),
    "H2CO": A._ads("COH2", [(0.68, 0, 0), (-0.68, 0, 0), (1.25, 0.91, 0.40), (1.25, -0.91, 0.40)], "pair", 2.1, (0, 90)),
    "H3CO": A._ads("OCH3", [(0, 0, 0), (0, 0, 1.42), (1.03, 0, 1.79), (-0.515, 0.892, 1.79), (-0.515, -0.892, 1.79)],
                   "atom", 2.0, (0,)),
    "HCOO": A._ads("O2CH", [(1.13, 0, 0), (-1.13, 0, 0), (0, 0, 0.60), (0, 0, 1.70)], "pair", 2.0, (0, 90)),
    "HCOOH": A._ads("OCOHH", [(0, 0, 0), (0.70, 0, 0.98), (2.02, 0, 0.80), (2.45, 0, 1.67), (0.15, 0, 1.92)],
                    "atom", 2.2, (0, 90, 180, 270)),
    "H2COOH": A._ads("OCOH3", [(0, 0, 0), (0, 0, 1.42), (1.30, 0, 1.95), (1.85, 0, 1.20), (-0.52, 0.89, 1.80),
                               (-0.52, -0.89, 1.80)], "atom", 2.0, (0, 90, 180, 270)),
    "COOH": A._ads("CO2H", [(0, 0, 0), (1.05, 0, 0.62), (-1.10, 0, 0.75), (-1.05, 0, 1.72)], "atom", 2.0, (0, 90)),
})
for _k in SPECIES:
    A.ADS[_k]["bonds"] = A.bonds(A.ADS[_k]["symbols"], A.ADS[_k]["positions"])


def published():
    """Zinc effect (eV) of each species implied by Table 2 of the published model: site b minus site a."""
    dE = {s[0]: micro.PAR[i, 1] - micro.PAR[i, 4] for i, s in enumerate(micro.STEPS)}
    h = dE[1] / 2                                   # H on site c against half an H2
    oh = dE[8] + dE[9] - h                          # OH on site c against H2O minus half an H2
    f = {}
    for s, (ads, co2, form, acid, hyd, split, meth, carb) in dict(a=(2, 4, 12, 14, 16, 18, 20, 22), b=(3, 5, 13, 15, 17, 19, 21, 23)).items():
        f["CO", s] = dE[ads]
        f["HCOO", s] = dE[co2] + h + dE[form]
        f["HCOOH", s] = f["HCOO", s] + h + dE[acid]
        f["H2COOH", s] = f["HCOOH", s] + h + dE[hyd]
        f["H2CO", s] = f["H2COOH", s] + dE[split] - oh
        f["H3CO", s] = f["H2CO", s] + h + dE[meth]
        f["COOH", s] = f["CO", s] + oh + dE[carb]
    return {x: float((f[x, "b"] - f[x, "a"]) / EV) for x in SPECIES}


def calculator(task, device=None):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    return FAIRChemCalculator(pretrained_mlip.get_predict_unit("uma-s-1p2p1", device=device), task_name=task)


# ------------------------------------------------------------------------------ slabs
def slabs(calc, cache, log=print):
    """Cu(211) and its zinc-decorated versions, relaxed. Returns {variant: (atoms, energy, anchor atoms)}."""
    path = f"{cache}/slabs.json"
    rec = A._load(path)
    if rec is None:
        a, a_exp = A.lattice_constant("Cu", calc)
        rec = dict(a=a, a_exp=a_exp)
        for v, n_zn in VARIANTS.items():
            s, step = _build(a, n_zn)
            e, n = A.relax(s, calc, 0.05, 200)
            rec[v] = dict(energy=e, steps=n, positions=s.positions.tolist())
        A._save(path, rec)
        log(f"Cu lattice constant from the model {rec['a']:.3f} A (experiment {rec['a_exp']:.3f}); three slabs relaxed")
    out = {}
    for v, n_zn in VARIANTS.items():
        s, step = _build(rec["a"], n_zn)
        s.positions = np.array(rec[v]["positions"])
        out[v] = (s, rec[v]["energy"], step)
    return out, rec


def _build(a, n_zn):
    s = A.make_slab("Cu", "211", a)
    z = s.positions[:, 2]
    step = np.where(z > z.max() - 0.3)[0]              # the row of atoms at the step edge
    assert len(step) == 3, f"expected three step atoms, found {len(step)}"
    for i in step[:n_zn]:
        s[i].symbol = "Zn"
    return s, (step[:n_zn] if n_zn else step)          # the atoms an adsorbate must touch: Zn where there is Zn


# ------------------------------------------------------------------------------ adsorption
def _at_step(atoms, n_slab, name, step):
    bind = [n_slab] if A.ADS[name]["bind"] == "atom" else [n_slab, n_slab + 1]
    return bool(min(atoms.get_distances(k, list(step), mic=True).min() for k in bind) <= REACH)


def adsorb_on(variant, slab, e_slab, step, name, calc, cache, coarse=(0.2, 40), fine=(0.05, 200), keep=4, max_sites=None):
    """Loose relaxation of every placement near the step, tight relaxation of the best few."""
    path = f"{cache}/{variant}_{name}.json"
    rec = A._load(path)
    if rec is not None:
        return rec
    t0 = time.time()
    sites = [s for s in A.find_sites(slab, A.DEPTH["211"])
             if np.linalg.norm(slab.positions[step] - np.array(s["center"]), axis=1).min() <= REACH]
    sites = sites[:max_sites] if max_sites else sites
    trials = []
    for s in sites:
        for ang in A.ADS[name]["angles"]:
            at = A.place(slab, name, s, ang)
            e, n = A.relax(at, calc, *coarse)
            trials.append(dict(site=s["kind"], angle=ang, e_coarse=e, atoms=at))
    done, last = 0, None
    for i in np.argsort([t["e_coarse"] for t in trials]):
        t = trials[i]
        if done >= keep:
            break
        if last is not None and abs(t["e_coarse"] - last) < 0.005:
            continue
        last = t["e_coarse"]
        e, n = A.relax(t["atoms"], calc, *fine)
        t.update(e_fine=e, steps_fine=n, status=A.check(t["atoms"], len(slab), name, slab),
                 at_step=_at_step(t["atoms"], len(slab), name, step))
        done += 1
    valid = [t for t in trials if t.get("status") == "ok" and t.get("at_step")]
    best = min(valid, key=lambda t: t["e_fine"]) if valid else None
    rec = dict(variant=variant, adsorbate=name, n_sites=len(sites), n_trials=len(trials), seconds=time.time() - t0,
               e_ads=(best["e_fine"] - e_slab) if best else None, site=best["site"] if best else None,
               positions=best["atoms"].positions.tolist() if best else None,
               trials=[{k: v for k, v in t.items() if k != "atoms"} for t in trials])
    A._save(path, rec)
    return rec


def run(calc, cache, species=SPECIES, log=print, **kw):
    """Resumable: one file per slab and species."""
    os.makedirs(cache, exist_ok=True)
    S, srec = slabs(calc, cache, log)
    jobs = [(v, x) for x in species for v in VARIANTS]
    t0, fresh = time.time(), 0
    for n, (v, x) in enumerate(jobs):
        new = not os.path.exists(f"{cache}/{v}_{x}.json")
        slab, e_slab, step = S[v]
        r = adsorb_on(v, slab, e_slab, step, x, calc, cache, **kw)
        if new:
            fresh += 1
            left = (time.time() - t0) / fresh * sum(not os.path.exists(f"{cache}/{a}_{b}.json") for a, b in jobs[n + 1:]) / 60
            log(f"[{n + 1}/{len(jobs)}] {x} on {v}: " + (f"{r['e_ads']:+.3f} eV at {r['site']}" if r["e_ads"] is not None else "no valid minimum at the step")
                + f", {r['n_trials']} placements, {r['seconds']:.0f}s | about {left:.0f} min left")
    return table(cache, species)


def table(cache, species=SPECIES):
    pub = published()
    rows = []
    for x in species:
        e = {}
        for v in VARIANTS:
            r = A._load(f"{cache}/{v}_{x}.json")
            e[v] = r["e_ads"] if r and r["e_ads"] is not None else np.nan
        rows.append(dict(species=x, published=pub[x], Zn3=e["Zn3"] - e["Cu"], Zn1=e["Zn1"] - e["Cu"], e_Cu=e["Cu"], e_Zn3=e["Zn3"], e_Zn1=e["Zn1"]))
    return pd.DataFrame(rows)


# ------------------------------------------------------------------------------ rules
def engine_check(T, column="Zn3"):
    """B1: mean absolute error of the zinc effect against the model's own inputs, and against 'zinc does nothing'."""
    from scipy.stats import spearmanr
    v = T.dropna(subset=[column])
    if len(v) < 5:
        return dict(valid=len(v), B1=False, note="fewer than five species with a valid pair")
    mae = float(np.abs(v[column] - v.published).mean())
    null = float(np.abs(v.published).mean())
    rho = float(spearmanr(v[column], v.published)[0])
    return dict(valid=len(v), MAE=mae, MAE_if_zinc_did_nothing=null, spearman=rho, B1=bool(mae <= 0.15 and mae < null))


def reactor_check(T, table_csv, column="Zn3"):
    """B2: the model's site-b species are moved to the computed zinc effect; everything else stays published."""
    U = classic.load(table_csv)
    v = T.dropna(subset=[column])
    shift = {f"{r.species}_b": float((r[column] - r.published) * EV) for _, r in v.iterrows()}
    P = micro.predict(U, species=shift)
    row, fp, cal = micro.score(U, P.rate.to_numpy(), f"microkinetic with the computed zinc effect ({column})")
    base, fb, _ = micro.score(U, micro.predict(U).rate.to_numpy(), "microkinetic, published")
    positive = bool(np.all(np.isfinite(P.rate)) and np.all(P.rate > 0))     # a net reverse rate cannot be scored
    return dict(shift_kJ=shift, row=row, fingerprint=fp, published_row=base, published_fingerprint=fb, positive=positive,
                B2=bool(positive and row["median"] < 51.36 and row["median"] <= 30.0), worst_residual=float(P.residual.max()))


# ====================================================================== phase 4b: formate, pinned down
CASES = [(3, 0), (3, 1), (3, 2), (3, 3), (4, 0), (4, 1), (4, 2), (4, 4)]     # (step atoms in the cell, of which Zn)


def _build_long(a, ny, n_zn):
    """Cu(211) with ny atoms along the step; the first n_zn step atoms (neighbours) are Zn."""
    from ase.build import fcc211
    from ase.constraints import FixAtoms
    s = fcc211("Cu", size=(3, ny, 4), a=a, vacuum=10.0)
    s.pbc = True
    z = s.positions[:, 2]
    s.set_constraint(FixAtoms(mask=z < z.min() + 0.5 * (z.max() - z.min()) - 1e-3))
    step = np.where(z > z.max() - 0.3)[0]
    assert len(step) == ny, f"expected {ny} step atoms, found {len(step)}"
    step = step[np.argsort(s.positions[step, 1])]
    for i in step[:n_zn]:
        s[i].symbol = "Zn"
    return s, (step[:n_zn] if n_zn else step)


def _slab_long(a, ny, n_zn, calc, cache):
    path = f"{cache}/slab_L{ny}Zn{n_zn}.json"
    rec = A._load(path)
    s, anchor = _build_long(a, ny, n_zn)
    if rec is None:
        e, n = A.relax(s, calc, 0.05, 200)
        rec = dict(energy=e, steps=n, positions=s.positions.tolist())
        A._save(path, rec)
    s.positions = np.array(rec["positions"])
    return s, rec["energy"], anchor


def second_formate(tag, slab, e_slab, anchor, first, calc, cache, coarse=(0.2, 40), fine=(0.05, 200), keep=4, max_sites=None):
    """A second formate beside the first one on the same step. Returns the crowding energy
    w = [E(2) - E(1)] - [E(1) - E(0)], positive when the neighbours push each other away."""
    path = f"{cache}/{tag}_HCOO_second.json"
    rec = A._load(path)
    if rec is not None:
        return rec
    t0, n0, spec = time.time(), len(slab), A.ADS["HCOO"]
    if first["positions"] is None:
        rec = dict(tag=tag, crowd=None, note="no first formate")
        A._save(path, rec)
        return rec
    base = slab.copy()
    from ase import Atoms
    base += Atoms(spec["symbols"], positions=np.array(first["positions"])[n0:])
    base.positions[:n0] = np.array(first["positions"])[:n0]
    sites = [s for s in A.find_sites(slab, A.DEPTH["211"])
             if np.linalg.norm(slab.positions[anchor] - np.array(s["center"]), axis=1).min() <= REACH]
    sites = sites[:max_sites] if max_sites else sites
    # distinct sites are listed once; the neighbour of the first formate is an equivalent site further
    # along the step, so every site is also tried at each step-atom spacing
    z = slab.positions[:, 2]
    ny = int((z > z.max() - 0.3).sum())
    along = slab.cell.array[1] / ny
    sites = [dict(s, center=(np.array(s["center"]) + k * along).tolist()) for s in sites for k in range(ny)]
    trials = []
    for s in sites:
        for ang in spec["angles"]:
            at = A.place(base, "HCOO", s, ang)
            e, n = A.relax(at, calc, *coarse)
            trials.append(dict(site=s["kind"], angle=ang, e_coarse=e, atoms=at))
    done, last = 0, None
    for i in np.argsort([t["e_coarse"] for t in trials]):
        t = trials[i]
        if done >= keep:
            break
        if last is not None and abs(t["e_coarse"] - last) < 0.005:
            continue
        last = t["e_coarse"]
        e, n = A.relax(t["atoms"], calc, *fine)
        at = t["atoms"]
        first_ok = A.bonds(at.get_chemical_symbols()[n0:n0 + 4], at.positions[n0:n0 + 4], at.cell, True) == spec["bonds"]
        first_at_step = bool(min(at.get_distances(k, list(anchor), mic=True).min() for k in (n0, n0 + 1)) <= REACH)
        t.update(e_fine=e, status=A.check(at, len(base), "HCOO", base), at_step=_at_step(at, len(base), "HCOO", anchor),
                 first_ok=bool(first_ok and first_at_step))
        done += 1
    valid = [t for t in trials if t.get("status") == "ok" and t.get("at_step") and t.get("first_ok")]
    best = min(valid, key=lambda t: t["e_fine"]) if valid else None
    e1 = first["e_ads"]
    rec = dict(tag=tag, n_trials=len(trials), seconds=time.time() - t0,
               e_second=(best["e_fine"] - e_slab - e1) if best else None,
               crowd=(best["e_fine"] - e_slab - 2 * e1) if best else None,
               trials=[{k: v for k, v in t.items() if k != "atoms"} for t in trials])
    A._save(path, rec)
    return rec


def run_formate(calc, cache, log=print, **kw):
    """Resumable. Formate on every case; a second formate on the two long cases (copper step, all-zinc step)."""
    os.makedirs(cache, exist_ok=True)
    path = f"{cache}/lattice.json"
    lat = A._load(path)
    if lat is None:
        a, a_exp = A.lattice_constant("Cu", calc)
        lat = dict(a=a, a_exp=a_exp)
        A._save(path, lat)
    log(f"Cu lattice constant from the model {lat['a']:.3f} A")
    for ny, n_zn in CASES:
        tag = f"L{ny}Zn{n_zn}"
        slab, e_slab, anchor = _slab_long(lat["a"], ny, n_zn, calc, cache)
        r = adsorb_on(tag, slab, e_slab, anchor, "HCOO", calc, cache, **kw)
        msg = f"{tag}: formate " + (f"{r['e_ads']:+.3f} eV at {r['site']}" if r["e_ads"] is not None else "no valid minimum")
        if ny == 4 and n_zn in (0, 4):
            c = second_formate(tag, slab, e_slab, anchor, r, calc, cache, **kw)
            msg += " | second formate: " + (f"crowding {c['crowd']:+.3f} eV" if c.get("crowd") is not None else "no valid pair")
        log(msg)
    return table_formate(cache)


def table_formate(cache):
    pub = published()["HCOO"]
    rows = []
    for ny, n_zn in CASES:
        r = A._load(f"{cache}/L{ny}Zn{n_zn}_HCOO.json")
        c = A._load(f"{cache}/L{ny}Zn{n_zn}_HCOO_second.json")
        rows.append(dict(step_atoms=ny, zn=n_zn, full=bool(n_zn == ny), e_ads=r["e_ads"] if r and r["e_ads"] is not None else np.nan,
                         crowd=c["crowd"] if c and c.get("crowd") is not None else np.nan))
    T = pd.DataFrame(rows)
    cu = T[T.zn == 0].set_index("step_atoms").e_ads
    T["zn_effect"] = [np.nan if r.zn == 0 else r.e_ads - cu[r.step_atoms] for r in T.itertuples()]
    T["published"] = pub
    return T


def reactor_formate(table_csv, zn_effect=None, eps_a=0.0, eps_b=0.0, label=""):
    """Reactor score with the formate on Cu/Zn moved to a computed zinc effect and/or with crowding (eV in, kJ/mol inside)."""
    U = classic.load(table_csv)
    species = None if zn_effect is None else {"HCOO_b": float((zn_effect - published()["HCOO"]) * EV)}
    crowd = {"HCOO_a": 2 * eps_a * EV, "HCOO_b": 2 * eps_b * EV}        # linear law: slope = twice the pair energy
    P = micro.predict(U, species=species, crowd=crowd)
    rate = P.rate.to_numpy()
    positive = bool(np.all(np.isfinite(rate)) and np.all(rate > 0))
    row, fp, _ = micro.score(U, rate, label)
    meas = classic.fingerprint(np.log(U.rate_fresh.to_numpy()), U, True)
    v = micro.verdict(row, fp, meas)
    return dict(label=label, median=row["median"], mean=row["mean"], worst=row["worst"], within20=row["within20"], level=row["absolute_ratio"],
                Ea=fp["Ea_kJ"], n_co=fp["n_co"], n_co2=fp["n_co2"], n_h2=fp["n_h2"], positive=positive, M3=bool(v["M3_fingerprint"]),
                formate_cover_max=float(P.HCOO_b.max()))


def verdict_formate(tables, table_csv, primary):
    """P1 spread, P2 robustness of the gain, P3 crowding. `tables` is {task: table_formate(...)}."""
    full = pd.concat([T[T.full].assign(task=t) for t, T in tables.items()]).dropna(subset=["zn_effect"])
    every = pd.concat([T[T.zn > 0].assign(task=t) for t, T in tables.items()]).dropna(subset=["zn_effect"])
    out = dict(full_values=[round(float(x), 3) for x in full.zn_effect], n_full=len(full), n_all=len(every))
    if len(full) >= 3:
        out["full_range"] = float(full.zn_effect.max() - full.zn_effect.min())
        out["P1"] = bool(out["full_range"] <= 0.10)
        runs = [reactor_formate(table_csv, zn_effect=float(r.zn_effect), label=f"{r.task}, {r.step_atoms} step atoms, all Zn") for r in full.itertuples()]
        out["runs"] = runs
        out["P2"] = bool(all(r["positive"] and r["median"] <= 17.7 for r in runs))
    T = tables[primary]
    c = T[(T.step_atoms == 4)].set_index("zn")
    if 0 in c.index and 4 in c.index and np.isfinite(c.crowd.get(0, np.nan)) and np.isfinite(c.crowd.get(4, np.nan)) and np.isfinite(c.zn_effect.get(4, np.nan)):
        r = reactor_formate(table_csv, zn_effect=float(c.zn_effect[4]), eps_a=float(c.crowd[0]), eps_b=float(c.crowd[4]), label=f"{primary}: computed zinc effect and crowding")
        out["crowding_run"] = r
        out["P3"] = bool(r["positive"] and r["median"] <= 10.0 and r["M3"])
    return out
