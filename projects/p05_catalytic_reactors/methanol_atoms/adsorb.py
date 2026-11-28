"""Project 6, phase 1: surface reaction energies of C1/C2 fragments with a
pretrained interatomic potential, compared with independent published DFT.

Everything here is model-agnostic: the calculator is any ASE calculator.
  calculator("uma")      FAIR Chemistry UMA, task oc20 (needs GPU + accepted licence)
  calculator("mace")     MACE-MP-0 (open general-purpose model, baseline)
  calculator("emt")      ASE effective-medium theory (code-path test only, not physics)

Reaction energies are taken as  ab* -> a* + b*  with every species adsorbed, so
no gas-phase reference energy enters:
    dE = E(slab+a) + E(slab+b) - E(slab+ab) - E(slab)
Each E(slab+x) is the lowest valid minimum over all distinct sites/orientations.
"""
import itertools
import json
import os
import re
import time

import numpy as np
from ase import Atoms
from ase.build import bulk, fcc111, fcc211
from ase.constraints import FixAtoms
from ase.data import atomic_numbers, covalent_radii, reference_states
from ase.optimize import LBFGS

FCC = ("Ni", "Cu", "Rh", "Pd", "Ag", "Ir", "Pt", "Au")
DEPTH = {"111": 0.5, "211": 1.8}          # how deep "surface atoms" reach, in angstrom


# ----------------------------------------------------------------- calculators
def calculator(name, device=None, model=None):
    if name == "emt":
        from ase.calculators.emt import EMT
        return EMT()
    if name == "mace":
        from mace.calculators import mace_mp
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        return mace_mp(model=model or "medium", device=device, default_dtype="float64")
    if name == "uma":
        from fairchem.core import FAIRChemCalculator, pretrained_mlip
        import torch
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        unit = pretrained_mlip.get_predict_unit(model or "uma-s-1p2p1", device=device)
        return FAIRChemCalculator(unit, task_name="oc20")
    raise ValueError(name)


# ------------------------------------------------------------------ adsorbates
def _ads(symbols, positions, bind, d0, angles):
    return dict(symbols=symbols, positions=np.array(positions, float), bind=bind,
                d0=d0, angles=angles)


ADS = {
    "H": _ads("H", [(0, 0, 0)], "atom", 1.7, (0,)),
    "CH": _ads("CH", [(0, 0, 0), (0, 0, 1.10)], "atom", 2.0, (0,)),
    "CH2": _ads("CH2", [(0, 0, 0), (0.92, 0, 0.60), (-0.92, 0, 0.60)], "atom", 2.0, (0, 90)),
    "CH3": _ads("CH3", [(0, 0, 0), (1.03, 0, 0.37), (-0.515, 0.892, 0.37),
                        (-0.515, -0.892, 0.37)], "atom", 2.05, (0,)),
    "CHCH": _ads("C2H2", [(0.68, 0, 0), (-0.68, 0, 0), (1.50, 0, 0.65), (-1.50, 0, 0.65)],
                 "center", 2.0, (0, 90)),
    "CH2CH2": _ads("C2H4", [(0.72, 0, 0), (-0.72, 0, 0), (1.25, 0.91, 0.40),
                            (1.25, -0.91, 0.40), (-1.25, 0.91, 0.40), (-1.25, -0.91, 0.40)],
                   "center", 2.1, (0, 90)),
    "CH2CH3": _ads("C2H5", [(0, 0, 0), (1.164, 0, 0.977), (-0.40, 0.89, 0.50),
                            (-0.40, -0.89, 0.50), (1.055, 0, 2.062), (1.908, 0.794, 0.927),
                            (1.908, -0.794, 0.927)], "atom", 2.05, (0, 90)),
}


def bonds(symbols, positions, cell=None, pbc=False):
    """Set of bonded index pairs (covalent radii * 1.25)."""
    a = Atoms(symbols, positions=positions, cell=cell, pbc=pbc)
    n = len(a)
    out = set()
    for i in range(n - 1):
        d = a.get_distances(i, list(range(i + 1, n)), mic=bool(np.any(pbc)))
        for j, dij in zip(range(i + 1, n), d):
            if dij < 1.25 * (covalent_radii[a.numbers[i]] + covalent_radii[a.numbers[j]]):
                out.add((i, j))
    return out


for _k, _v in ADS.items():
    _v["bonds"] = bonds(_v["symbols"], _v["positions"])


# ----------------------------------------------------------------------- slabs
def lattice_constant(metal, calc):
    """Model-consistent fcc lattice constant: scan +-5 % around experiment, cubic fit."""
    a_exp = reference_states[atomic_numbers[metal]]["a"]
    scale = np.linspace(0.95, 1.05, 9)
    e = []
    for s in scale:
        b = bulk(metal, "fcc", a=a_exp * s)
        b.calc = calc
        e.append(b.get_potential_energy())
    fine = np.linspace(0.95, 1.05, 2001)
    a = a_exp * fine[np.argmin(np.polyval(np.polyfit(scale, e, 3), fine))]
    return float(a), float(a_exp)


def make_slab(metal, facet, a):
    build = {"111": fcc111, "211": fcc211}[facet]
    s = build(metal, size=(3, 3, 4), a=a, vacuum=10.0)
    s.pbc = True
    z = s.positions[:, 2]
    s.set_constraint(FixAtoms(mask=z < z.min() + 0.5 * (z.max() - z.min()) - 1e-3))
    return s


# ----------------------------------------------------------------------- sites
def find_sites(slab, depth):
    """Symmetry-distinct ontop / bridge / 3-fold / 4-fold sites of the exposed atoms."""
    pos, cell = slab.positions, slab.cell.array
    z = pos[:, 2]
    surf = np.where(z > z.max() - depth)[0]
    pts, home = [], []
    for i in surf:
        for sx in (-1, 0, 1):
            for sy in (-1, 0, 1):
                pts.append(pos[i] + sx * cell[0] + sy * cell[1])
                home.append(sx == 0 and sy == 0)
    pts, home = np.array(pts), np.array(home)
    el = np.repeat(np.array(slab.get_chemical_symbols())[surf], 9)
    D = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    nn = D[D > 0.1].min()
    near = D < 1.2 * nn
    np.fill_diagonal(near, False)
    allpos = np.array([pos[i] + sx * cell[0] + sy * cell[1] for i in range(len(pos))
                       for sx in (-1, 0, 1) for sy in (-1, 0, 1)])
    cand = []
    for p in np.where(home)[0]:
        cand.append(("ontop", (p,)))
        nb = np.where(near[p])[0]
        cand += [("bridge", (p, q)) for q in nb]
        cand += [("hollow3", (p, q, r)) for q, r in itertools.combinations(nb, 2) if near[q, r]]
        for q in np.where((D[p] > 1.3 * nn) & (D[p] < 1.5 * nn))[0]:
            mid = 0.5 * (pts[p] + pts[q])
            if (np.linalg.norm(allpos - mid, axis=1) < 0.85 * nn).sum() <= 5:   # exposed square
                cand.append(("hollow4", (p, q)))
    sites, seen = [], set()
    for kind, members in cand:
        m = list(members)
        c = pts[m].mean(axis=0)
        fp = (kind, tuple(sorted(el[m])), tuple(sorted(np.round(pts[m, 2] - z.max(), 1))),
              tuple(np.round(np.sort(np.linalg.norm(allpos - c, axis=1))[:10], 1)))
        if fp in seen:
            continue
        seen.add(fp)
        if kind == "ontop":
            other = np.argsort(D[m[0]])[1]
            v = pts[other] - c
        else:
            v = pts[m[0]] - c
        ang = float(np.degrees(np.arctan2(v[1], v[0]))) if np.hypot(v[0], v[1]) > 1e-3 else 0.0
        r = float(np.linalg.norm(pts[m] - c, axis=1).mean())
        sites.append(dict(kind=kind, center=c.tolist(), r=r, angle=ang,
                          ztop=float(pts[m, 2].max())))
    return sites


def place(slab, name, site, extra_angle):
    """Slab + adsorbate at a site; the adsorbate is lifted until nothing overlaps."""
    spec = ADS[name]
    phi = np.radians(site["angle"] + extra_angle)
    R = np.array([[np.cos(phi), -np.sin(phi), 0], [np.sin(phi), np.cos(phi), 0], [0, 0, 1]])
    p = spec["positions"] @ R.T
    ref = p[0] if spec["bind"] == "atom" else p[:2].mean(axis=0)
    c = np.array(site["center"])
    h = np.sqrt(max(spec["d0"] ** 2 - site["r"] ** 2, 0.5 ** 2))
    ads = Atoms(spec["symbols"], positions=p - ref + c + [0, 0, h])
    rs = covalent_radii[slab.numbers]
    ra = covalent_radii[ads.numbers]
    for _ in range(40):
        both = slab + ads
        ok = True
        for k in range(len(ads)):
            d = both.get_distances(len(slab) + k, list(range(len(slab))), mic=True)
            if np.any(d < 0.80 * (rs + ra[k]) + 0.25):
                ok = False
                break
        if ok:
            break
        ads.positions[:, 2] += 0.1
    out = slab.copy()
    out += ads
    return out


def check(atoms, n_slab, name, slab_ref):
    """Reject minima where the adsorbate fell apart, flew away, or the slab rebuilt."""
    spec = ADS[name]
    idx = list(range(n_slab, len(atoms)))
    b = bonds(atoms.get_chemical_symbols()[n_slab:], atoms.positions[idx], atoms.cell, True)
    if b != spec["bonds"]:
        return "adsorbate changed"
    heavy = n_slab if spec["bind"] == "atom" else [n_slab, n_slab + 1]
    for k in np.atleast_1d(heavy):
        d = atoms.get_distances(int(k), list(range(n_slab)), mic=True)
        lim = 1.25 * (covalent_radii[atoms.numbers[k]] + covalent_radii[atoms.numbers[:n_slab]]) + 0.3
        if np.any(d < lim):
            break
    else:
        return "desorbed"
    move = atoms.positions[:n_slab] - slab_ref.positions
    move -= np.round(move @ np.linalg.inv(atoms.cell.array)) @ atoms.cell.array
    if np.linalg.norm(move, axis=1).max() > 1.5:
        return "slab rebuilt"
    return "ok"


# --------------------------------------------------------------------- relaxing
def relax(atoms, calc, fmax, steps):
    atoms.calc = calc
    opt = LBFGS(atoms, logfile=None)
    opt.run(fmax=fmax, steps=steps)
    return float(atoms.get_potential_energy()), int(opt.get_number_of_steps())


def _load(path):
    return json.load(open(path)) if os.path.exists(path) else None


def _save(path, obj):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = path + ".tmp"
    json.dump(obj, open(tmp, "w"))
    os.replace(tmp, path)


def slab_energy(metal, facet, calc, cache, log=print):
    path = f"{cache}/{metal}_{facet}_slab.json"
    rec = _load(path)
    if rec is None:
        a, a_exp = lattice_constant(metal, calc)
        s = make_slab(metal, facet, a)
        e, n = relax(s, calc, 0.05, 200)
        rec = dict(a=a, a_exp=a_exp, energy=e, steps=n, positions=s.positions.tolist())
        _save(path, rec)
        log(f"  slab {metal}({facet}): a = {a:.3f} (exp {a_exp:.3f}), {n} steps")
    s = make_slab(metal, facet, rec["a"])
    s.positions = np.array(rec["positions"])
    return s, rec


def adsorb(metal, facet, name, calc, cache, coarse=(0.2, 40), fine=(0.05, 200), keep=3,
           log=print):
    """Two stages: loose relaxation of every placement, tight relaxation of the best few."""
    path = f"{cache}/{metal}_{facet}_{name}.json"
    rec = _load(path)
    if rec is not None:
        return rec
    slab, srec = slab_energy(metal, facet, calc, cache, log)
    sites = find_sites(slab, DEPTH[facet])
    t0 = time.time()
    trials = []
    for s in sites:
        for ang in ADS[name]["angles"]:
            at = place(slab, name, s, ang)
            e, n = relax(at, calc, *coarse)
            trials.append(dict(site=s["kind"], angle=ang, e_coarse=e, steps=n, atoms=at))
    order = np.argsort([t["e_coarse"] for t in trials])
    done, last = 0, None
    for i in order:
        t = trials[i]
        if done >= keep:
            break
        if last is not None and abs(t["e_coarse"] - last) < 0.005:
            continue                                   # same basin as the previous one
        last = t["e_coarse"]
        e, n = relax(t["atoms"], calc, *fine)
        t.update(e_fine=e, steps_fine=n, status=check(t["atoms"], len(slab), name, slab))
        done += 1
    valid = [t for t in trials if t.get("status") == "ok"]
    best = min(valid, key=lambda t: t["e_fine"]) if valid else None
    rec = dict(metal=metal, facet=facet, adsorbate=name, n_sites=len(sites),
               n_trials=len(trials), seconds=time.time() - t0,
               energy=best["e_fine"] if best else None,
               site=best["site"] if best else None,
               e_ads_raw=(best["e_fine"] - srec["energy"]) if best else None,
               positions=best["atoms"].positions.tolist() if best else None,
               trials=[{k: v for k, v in t.items() if k != "atoms"} for t in trials])
    _save(path, rec)
    return rec


# ------------------------------------------------------------------- reference
def read_catapp(path):
    """Independent RPBE reaction energies from the CatApp file, surface-only reactions."""
    import pandas as pd
    df = pd.read_csv(path)
    assert list(df.columns) == ["reaction_energy", "activation_energy", "surface", "ab", "a",
                                "b", "reference", "url", "dataset"], list(df.columns)
    m = df["surface"].str.extract(r"^([A-Z][a-z]?)\((111|211)\)$")
    df["metal"], df["facet"] = m[0], m[1]
    sp = {c: df[c].astype(str) for c in ("ab", "a", "b")}
    ok = df["metal"].isin(FCC) & df["dataset"].str.contains("RPBE") \
        & ~df["dataset"].str.contains("BEP") & (df["reference"] != "CatApp BEP")
    for c in sp:
        ok &= sp[c].str.endswith("*") & sp[c].str[:-1].isin(ADS)
        df[c] = sp[c].str[:-1]
    out = df[ok].copy()
    out["reaction"] = out["ab"] + " -> " + out["a"] + " + " + out["b"]
    out = out.groupby(["metal", "facet", "reaction", "ab", "a", "b"], as_index=False).agg(
        dft=("reaction_energy", "mean"), n_rows=("reaction_energy", "size"),
        spread=("reaction_energy", lambda x: x.max() - x.min()),
        reference=("reference", "first"))
    return out.sort_values(["reaction", "facet", "metal"]).reset_index(drop=True)


def jobs(ref):
    need = set()
    for r in ref.itertuples():
        for sp in (r.ab, r.a, r.b):
            need.add((r.metal, r.facet, sp))
    return sorted(need, key=lambda t: (t[1], t[0], t[2]))


def run(ref, calc, cache, log=print):
    todo = jobs(ref)
    t0, fresh = time.time(), 0
    for k, (metal, facet, sp) in enumerate(todo, 1):
        new = not os.path.exists(f"{cache}/{metal}_{facet}_{sp}.json")
        rec = adsorb(metal, facet, sp, calc, cache, log=log)
        fresh += new
        if new:
            left = len([1 for j in todo[k:] if not os.path.exists(f"{cache}/{j[0]}_{j[1]}_{j[2]}.json")])
            eta = (time.time() - t0) / fresh * left / 60
            log(f"[{k}/{len(todo)}] {metal}({facet}) {sp:7s} site={rec['site']} "
                f"trials={rec['n_trials']} {rec['seconds']:.0f}s  about {eta:.0f} min left")
    return score(ref, cache)


def score(ref, cache):
    rows = []
    for r in ref.itertuples():
        e = {}
        for sp in (r.ab, r.a, r.b):
            rec = _load(f"{cache}/{r.metal}_{r.facet}_{sp}.json")
            e[sp] = rec["energy"] if rec else None
        srec = _load(f"{cache}/{r.metal}_{r.facet}_slab.json")
        if srec is None or any(v is None for v in e.values()):
            model = np.nan
        else:
            model = e[r.a] + e[r.b] - e[r.ab] - srec["energy"]
        rows.append(model)
    out = ref.copy()
    out["model"] = rows
    out["error"] = out["model"] - out["dft"]
    # null rule: the mean published value of the same reaction on the other surfaces
    null = []
    for r in out.itertuples():
        others = out[(out["reaction"] == r.reaction) & (out.index != r.Index)]["dft"]
        null.append(others.mean() if len(others) else np.nan)
    out["null"] = null
    return out


def summary(tab):
    from scipy.stats import spearmanr
    ok = tab.dropna(subset=["model"])
    both = ok.dropna(subset=["null"])
    return dict(n_reference=len(tab), n_scored=len(ok),
                failed=int(tab["model"].isna().sum()),
                mae=float(ok["error"].abs().mean()),
                bias=float(ok["error"].mean()),
                rmse=float(np.sqrt((ok["error"] ** 2).mean())),
                spearman=float(spearmanr(ok["dft"], ok["model"])[0]) if len(ok) > 2 else np.nan,
                mae_null=float((both["null"] - both["dft"]).abs().mean()),
                mae_model_same_rows=float(both["error"].abs().mean()))


if __name__ == "__main__":
    import sys
    name, csv, cache = sys.argv[1:4]
    tab = run(read_catapp(csv), calculator(name), cache)
    print(tab.to_string())
    print(summary(tab))
