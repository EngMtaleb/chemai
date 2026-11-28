#!/usr/bin/env python3
"""Clean the methanol-synthesis Berty-reactor deposit (Edmond, doi:10.17617/3.ANXNFF, CC BY 4.0).

Usage:
    python clean_methanol.py RAW_DIR OUT_DIR

RAW_DIR holds the unzipped deposit (MeOH_xxx_Inlet.csv, MeOH_xxx_Outlet.csv, DataInfo.csv,
DataInfo-1.csv). Nothing in RAW_DIR is modified.

Policy: rows are flagged, not deleted. The only rows removed are completely empty lines.
Raw measured values are never changed; estimates and derived values go into new columns.

Outputs in OUT_DIR:
    experiments.csv         one row per experiment (64)
    activity_published.csv  the published activity table, as deposited, with clean column names
    inlet_clean.parquet     reactor inlet log (about 1 or 2 Hz) with flags and molar flows
    outlet_gc_clean.csv     outlet gas-chromatograph rows with flags and estimated times
    defects_log.csv         every defect found, with its count and the action taken
    cleaning_summary.json   row accounting
"""
import glob
import json
import os
import re
import sys

import numpy as np
import pandas as pd

MOLAR_MASS = {"CO2": 44.0095, "CO": 28.0101, "H2": 2.01588, "N2": 28.0134}  # g/mol
NL_PER_MOL = 22.414  # normal litres per mol (0 degC, 1 atm)
GAP_S = 10.0         # an inlet-log pause longer than this starts a new block
NO_INLET_S = 5.0     # a GC row farther than this from any inlet sample has no inlet data
P_LOW_PA = 1.0e5     # below 1 bar absolute the reactor is depressurised
YSUM_LOW = 0.90      # GC mole fractions summing below this are flagged

IN_COLS = ["t_raw", "m_co2_g_h", "m_co_g_h", "m_h2_g_h", "m_n2_g_h", "p_pa",
           "t_above_k", "t_below_k", "t_jacket1_k", "t_jacket2_k", "stirrer_rpm"]
OUT_COLS = ["t_raw", "y_meoh", "y_co2", "y_co", "y_h2", "y_h2o", "y_n2"]
Y_COLS = OUT_COLS[1:]

DEFECTS = []


def defect(code, severity, scope, where, count, description, action):
    DEFECTS.append(dict(code=code, severity=severity, scope=scope, where=where,
                        count=count, description=description, action=action))


def timestamp_format(first):
    if re.match(r"^\d{2}\.\d{2}\.\d{4} \d", first):
        return "dmy_1s"       # dd.mm.yyyy HH:MM:SS, one-second resolution
    if re.match(r"^\d{4}-\d{2}-\d{2} \d", first):
        return "iso_ms"       # ISO with milliseconds
    if re.match(r"^\d{1,2}:\d{2}\.\d$", first):
        return "mmss_only"    # minutes:seconds only, date and hour lost
    raise ValueError("unknown timestamp format: " + first)


def elapsed_from_mmss(s):
    """Seconds since the top of the first hour, unwrapping each hour roll-over."""
    p = s.str.extract(r"^(\d{1,2}):(\d{2}\.\d)$")
    sec = p[0].astype(float) * 60 + p[1].astype(float)
    wraps = (sec.diff() < -1800).cumsum()
    return sec + 3600 * wraps


def read_tables(raw_dir):
    d0 = pd.read_csv(os.path.join(raw_dir, "DataInfo.csv"), encoding="utf-8-sig")
    d1 = pd.read_csv(os.path.join(raw_dir, "DataInfo-1.csv"), encoding="utf-8-sig")
    d0.columns = ["eid", "charge", "catalyst_mass_g", "runtime_d", "gas_volume_ml", "activity"]
    d1.columns = ["eid", "charge", "catalyst_mass_g", "runtime_d", "tos_d", "gas_volume_ml", "activity"]
    return d0, d1


def main(raw_dir, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    d0, d1 = read_tables(raw_dir)
    info = d1.drop_duplicates("eid").set_index("eid")

    inlet_files = sorted(glob.glob(os.path.join(raw_dir, "MeOH_*_Inlet.csv")))
    outlet_files = sorted(glob.glob(os.path.join(raw_dir, "MeOH_*_Outlet.csv")))
    ids = [os.path.basename(f)[:8] for f in inlet_files]
    assert ids == [os.path.basename(f)[:8] for f in outlet_files], "inlet/outlet files do not pair"

    charge_t0 = {}          # first inlet timestamp of each catalyst charge
    inlet_all, outlet_all, exp_rows = [], [], []
    acc = dict(inlet_raw=0, inlet_empty_dropped=0, inlet_clean=0, outlet_raw=0, outlet_clean=0)

    for eid, f_in, f_out in zip(ids, inlet_files, outlet_files):
        a = pd.read_csv(f_in, dtype={0: str})
        b = pd.read_csv(f_out, dtype={0: str})
        assert a.shape[1] == 11 and b.shape[1] == 7, eid
        a.columns, b.columns = IN_COLS, OUT_COLS
        acc["inlet_raw"] += len(a)
        acc["outlet_raw"] += len(b)

        # ---- completely empty lines (the only rows removed) -------------------------
        for c in IN_COLS[1:]:
            a[c] = pd.to_numeric(a[c], errors="coerce")
        empty = a[IN_COLS[1:]].isna().all(axis=1)   # such lines carry "NaT" as timestamp
        if empty.any():
            defect("IN-EMPTY", "minor", "experiment", eid, int(empty.sum()),
                   "inlet lines with no timestamp and no values (written as NaT, NaN, ...)",
                   "rows dropped")
            acc["inlet_empty_dropped"] += int(empty.sum())
            a = a[~empty].reset_index(drop=True)
        for c in Y_COLS:
            b[c] = pd.to_numeric(b[c], errors="coerce")

        # ---- timestamps -------------------------------------------------------------
        fmt = timestamp_format(a.t_raw.iloc[0])
        assert timestamp_format(b.t_raw.iloc[0]) == fmt, eid
        charge = int(info.loc[eid, "charge"])
        a["f_ts_estimated"] = np.int8(0)
        date_reconstructed = False
        if fmt == "iso_ms":
            a["t"] = pd.to_datetime(a.t_raw, format="ISO8601")
            b["t_logged"] = pd.to_datetime(b.t_raw, format="ISO8601")
        elif fmt == "dmy_1s":
            t = pd.to_datetime(a.t_raw, format="%d.%m.%Y %H:%M:%S")
            run = (t != t.shift()).cumsum()
            k = t.groupby(run).cumcount()
            n = t.groupby(run).transform("size")
            assert n.max() <= 2, eid
            a["t"] = t + pd.to_timedelta(k / n, unit="s")
            a.loc[k > 0, "f_ts_estimated"] = np.int8(1)
            b["t_logged"] = pd.to_datetime(b.t_raw, format="%d.%m.%Y %H:%M:%S")
            defect("IN-TS-1S", "minor", "experiment", eid, int((k > 0).sum()),
                   "inlet logged twice per second but timestamps keep whole seconds only",
                   "second row of each pair shifted by 0.5 s and flagged f_ts_estimated")
        else:  # mmss_only: rebuild date and hour from the published catalyst runtime
            target = charge_t0[charge] + pd.Timedelta(days=float(info.loc[eid, "runtime_d"]))
            ea, eb = elapsed_from_mmss(a.t_raw), elapsed_from_mmss(b.t_raw)
            base = target.floor("h")
            a["t"] = base + pd.to_timedelta(ea, unit="s")
            b["t_logged"] = base + pd.to_timedelta(eb, unit="s")
            a["f_ts_estimated"] = np.int8(1)
            date_reconstructed = True
            resid = abs((a.t.iloc[0] - target).total_seconds())
            assert resid < 60, (eid, resid)
            defect("TS-DATE-LOST", "major", "experiment", eid, len(a) + len(b),
                   "timestamps hold minutes and seconds only; date and hour are missing",
                   "date and hour rebuilt from charge start + published runtime "
                   "(first stamp agrees within %.2f s); all rows flagged" % resid)
        charge_t0.setdefault(charge, a.t.iloc[0])
        assert a.t.is_monotonic_increasing, eid
        t_start, t_end = a.t.iloc[0], a.t.iloc[-1]

        # ---- inlet: blocks, flags, derived flows --------------------------------------
        dt = a.t.diff().dt.total_seconds()
        a["block"] = (dt > GAP_S).cumsum().astype("int16")
        gaps = dt[dt > GAP_S]
        if len(gaps):
            defect("IN-GAP", "major" if gaps.max() > 600 else "minor", "experiment", eid, len(gaps),
                   "pauses in the inlet log longer than %g s (longest %.0f s, total %.0f s)"
                   % (GAP_S, gaps.max(), gaps.sum()),
                   "log split into numbered blocks (column block)")
        a["f_neg_co2"] = (a.m_co2_g_h < 0).astype("int8")
        a["f_p_low"] = (a.p_pa < P_LOW_PA).astype("int8")
        a["f_rpm_missing"] = a.stirrer_rpm.isna().astype("int8")
        if a.f_neg_co2.any():
            defect("IN-NEG-CO2", "minor", "experiment", eid, int(a.f_neg_co2.sum()),
                   "negative CO2 mass flow (lowest %.3f g/h)" % a.m_co2_g_h.min(),
                   "raw value kept and flagged; treated as zero in the molar flows")
        if a.f_p_low.any():
            defect("IN-P-LOW", "minor", "experiment", eid, int(a.f_p_low.sum()),
                   "pressure below 1 bar, of which %d rows negative" % int((a.p_pa < 0).sum()),
                   "flagged f_p_low")
        if a.f_rpm_missing.any():
            defect("IN-RPM-NA", "minor", "experiment", eid, int(a.f_rpm_missing.sum()),
                   "stirrer speed not recorded (%d of %d rows)" % (a.f_rpm_missing.sum(), len(a)),
                   "left empty and flagged f_rpm_missing")
        other_na = int(a[IN_COLS[1:-1]].isna().sum().sum())
        assert other_na == 0, (eid, other_na)
        for sp, col in (("co2", "m_co2_g_h"), ("co", "m_co_g_h"), ("h2", "m_h2_g_h"), ("n2", "m_n2_g_h")):
            a["n_%s_mol_h" % sp] = a[col].clip(lower=0) / MOLAR_MASS[sp.upper()]
        ncols = ["n_co2_mol_h", "n_co_mol_h", "n_h2_mol_h", "n_n2_mol_h"]
        a["n_total_mol_h"] = a[ncols].sum(axis=1)
        for sp in ("co2", "co", "h2", "n2"):
            a["x_%s" % sp] = a["n_%s_mol_h" % sp] / a.n_total_mol_h
        a["flow_nl_min"] = a.n_total_mol_h * NL_PER_MOL / 60
        a["p_bar"] = a.p_pa / 1e5
        a["t_reactor_c"] = (a.t_above_k + a.t_below_k) / 2 - 273.15
        a["t_s"] = (a.t - t_start).dt.total_seconds()
        a.insert(0, "eid", eid)

        # ---- outlet GC: collapsed timestamps -------------------------------------------
        tl = b.t_logged
        assert (tl.diff().dt.total_seconds().dropna() >= 0).all(), eid
        run = (tl != tl.shift()).cumsum()
        collapsed = (tl.groupby(run).transform("size") > 1).to_numpy()
        valid_step = tl[~collapsed].diff().dt.total_seconds()
        valid_step = valid_step[(valid_step > 60) & (valid_step < 130)]
        gc_step = float(valid_step.median())
        t_est = tl.copy()
        quality = np.array(["ok"] * len(b), dtype=object)
        i = 0
        while i < len(b):
            if not collapsed[i]:
                i += 1
                continue
            j = i
            while j < len(b) and collapsed[j]:
                j += 1
            m = j - i                                  # rows i..j-1 have no usable stamp
            prev_t = tl.iloc[i - 1] if i > 0 else None
            next_t = tl.iloc[j] if j < len(b) else None
            if prev_t is not None and next_t is not None:
                step = (next_t - prev_t) / (m + 1)
                est = [prev_t + step * (k + 1) for k in range(m)]
                label = "est_in_gap"
            elif prev_t is not None:
                est = [prev_t + pd.Timedelta(seconds=gc_step * (k + 1)) for k in range(m)]
                label = "est_after_log_end"
            else:
                est = [next_t - pd.Timedelta(seconds=gc_step * (m - k)) for k in range(m)]
                label = "est_before_log_start"
            t_est.iloc[i:j] = est
            quality[i:j] = label
            i = j
        b["t"] = t_est
        b["t_quality"] = quality
        n_coll = int(collapsed.sum())
        if n_coll:
            kinds = pd.Series(quality[collapsed]).value_counts().to_dict()
            defect("GC-TS-COLLAPSED", "major" if n_coll > 20 else "minor", "experiment", eid, n_coll,
                   "GC rows that share one timestamp: they were measured while the inlet log "
                   "was paused or had ended (%s)" % ", ".join("%s: %d" % kv for kv in kinds.items()),
                   "time estimated in column t (logged value kept in t_logged); quality in t_quality")
        assert b.t.is_monotonic_increasing, eid

        # nearest inlet sample for every GC row
        ti = a.t.to_numpy().astype("datetime64[ns]").astype("int64")
        tg = b.t.to_numpy().astype("datetime64[ns]").astype("int64")
        pos = np.clip(np.searchsorted(ti, tg), 1, len(ti) - 1)
        nearest = np.minimum(np.abs(tg - ti[pos - 1]), np.abs(ti[pos] - tg)) / 1e9
        b["inlet_dt_s"] = nearest
        b["f_no_inlet"] = (nearest > NO_INLET_S).astype("int8")
        idx_near = np.where(np.abs(tg - ti[pos - 1]) <= np.abs(ti[pos] - tg), pos - 1, pos)
        b["block"] = a.block.to_numpy()[idx_near]
        if b.f_no_inlet.any():
            defect("GC-NO-INLET", "major" if b.f_no_inlet.sum() > 20 else "minor", "experiment", eid,
                   int(b.f_no_inlet.sum()),
                   "GC rows with no inlet sample within %g s (feed conditions unknown)" % NO_INLET_S,
                   "flagged f_no_inlet")
        b["f_edge_stamp"] = (((tl == t_start) | (tl == t_end)) & ~collapsed).astype("int8")
        b["y_sum"] = b[Y_COLS].sum(axis=1)
        b["f_neg_y"] = (b[Y_COLS] < 0).any(axis=1).astype("int8")
        b["f_ysum_low"] = (b.y_sum < YSUM_LOW).astype("int8")
        assert int(b[Y_COLS].isna().sum().sum()) == 0, eid
        if b.f_neg_y.any():
            defect("GC-NEG-Y", "minor", "experiment", eid, int(b.f_neg_y.sum()),
                   "GC rows with a negative mole fraction (%s)" % ", ".join(
                       "%s: %d" % (c, int((b[c] < 0).sum())) for c in Y_COLS if (b[c] < 0).any()),
                   "raw value kept and flagged f_neg_y")
        if b.f_ysum_low.any():
            defect("GC-YSUM-LOW", "minor", "experiment", eid, int(b.f_ysum_low.sum()),
                   "GC rows whose mole fractions sum below %.2f (lowest %.3f)" % (YSUM_LOW, b.y_sum.min()),
                   "flagged f_ysum_low")
        b["t_s"] = (b.t - t_start).dt.total_seconds()
        b["f_date_reconstructed"] = np.int8(date_reconstructed)
        b.insert(0, "eid", eid)

        logged_s = float(dt[dt <= GAP_S].sum())
        exp_rows.append(dict(
            eid=eid, charge=charge,
            catalyst_mass_g_published=float(info.loc[eid, "catalyst_mass_g"]),
            gas_volume_ml=float(info.loc[eid, "gas_volume_ml"]),
            runtime_d_published=float(info.loc[eid, "runtime_d"]),
            tos_d_published=float(info.loc[eid, "tos_d"]),
            n_activity_values=int(d1[d1.eid == eid].activity.notna().sum()),
            t_start=t_start, t_end=t_end,
            span_h=(t_end - t_start).total_seconds() / 3600, logged_h=logged_s / 3600,
            timestamp_format=fmt, date_reconstructed=int(date_reconstructed),
            inlet_rows=len(a), inlet_rate_hz=round(1 / float(dt[dt <= GAP_S].median() if fmt != "dmy_1s" else 0.5), 2),
            n_blocks=int(a.block.max()) + 1, longest_gap_s=float(gaps.max()) if len(gaps) else 0.0,
            gc_rows=len(b), gc_step_s=gc_step, gc_rows_time_estimated=n_coll,
            gc_rows_no_inlet=int(b.f_no_inlet.sum()), gc_rows_neg_y=int(b.f_neg_y.sum()),
            gc_rows_ysum_low=int(b.f_ysum_low.sum()), gc_y_sum_median=float(b.y_sum.median()),
            inlet_rows_neg_co2=int(a.f_neg_co2.sum()), inlet_rows_p_low=int(a.f_p_low.sum()),
            stirrer_recorded=int(a.f_rpm_missing.sum() == 0)))
        inlet_all.append(a.drop(columns=["t_raw"]))
        outlet_all.append(b.drop(columns=["t_raw"]))
        acc["inlet_clean"] += len(a)
        acc["outlet_clean"] += len(b)

    exp = pd.DataFrame(exp_rows)
    inlet = pd.concat(inlet_all, ignore_index=True)
    outlet = pd.concat(outlet_all, ignore_index=True)

    # ---- dataset-level checks on the two information tables ------------------------------
    nums = [int(e[5:]) for e in ids]
    missing = ["MeOH_%03d" % k for k in range(min(nums), max(nums) + 1) if k not in nums]
    defect("SET-MISSING-IDS", "major", "dataset", "MeOH_%03d..MeOH_%03d" % (min(nums), max(nums)), len(missing),
           "experiment numbers absent from the deposit: " + " ".join(m[5:] for m in missing),
           "none possible; time between experiments is not covered by data")
    not_in_info = sorted(set(ids) - set(d1.eid))
    no_files = sorted(set(d1.eid) - set(ids))
    if not_in_info or no_files:
        defect("SET-INFO-MISMATCH", "major", "dataset", "DataInfo-1.csv", len(not_in_info) + len(no_files),
               "files without info row: %s; info rows without files: %s" % (not_in_info, no_files), "listed")
    exp["mass_differs_from_charge"] = 0
    for ch, g in exp.groupby("charge"):
        mode = g.catalyst_mass_g_published.mode().iloc[0]
        odd = g[g.catalyst_mass_g_published != mode]
        if len(odd):
            exp.loc[odd.index, "mass_differs_from_charge"] = 1
            defect("INFO-MASS", "major", "charge", "charge %d" % ch, len(odd),
                   "catalyst mass listed as %s g for %s while the rest of the charge has %s g"
                   % (", ".join("%g" % v for v in sorted(odd.catalyst_mass_g_published.unique())),
                      " ".join(odd.eid), "%g" % mode),
                   "published value kept; column mass_differs_from_charge set to 1")
    blank = d1[d1.activity.isna()]
    defect("INFO-ACT-BLANK", "info", "dataset", "DataInfo-1.csv", len(blank),
           "info rows without a published activity value (%d rows carry one)" % d1.activity.notna().sum(),
           "left empty")
    m = d0.merge(d1.drop_duplicates("eid"), on="eid", suffixes=("_0", "_1"))
    diff = m[(m.activity_0.fillna(-1) - m.activity_1.fillna(-1)).abs() > 1e-9]
    if len(diff):
        defect("INFO-TWO-TABLES", "minor", "dataset", "DataInfo.csv vs DataInfo-1.csv", len(diff),
               "activity differs between the two information tables for: " + " ".join(diff.eid),
               "DataInfo-1.csv used (it also carries time on stream)")
    for ch, g in exp.groupby("charge"):
        defect("SET-COVERAGE", "major" if g.logged_h.sum() / 24 < 0.9 * g.tos_d_published.max() else "info",
               "charge", "charge %d" % ch, len(g),
               "files cover %.2f d of logged operation; last published time on stream %.2f d; "
               "last published runtime %.1f d"
               % (g.logged_h.sum() / 24, g.tos_d_published.max(), g.runtime_d_published.max()),
               "none possible; history between files is unknown")
    n_edge = int(outlet.f_edge_stamp.sum())
    defect("GC-EDGE-STAMP", "info", "dataset", "all experiments", n_edge,
           "GC rows stamped exactly at the first or last inlet timestamp of their file "
           "(true sampling time may differ by up to one GC interval)", "flagged f_edge_stamp")
    defect("GC-YSUM-BIAS", "major", "dataset", "all experiments", len(outlet),
           "GC mole fractions do not sum to one: median %.4f (5th to 95th percentile %.4f to %.4f)"
           % (outlet.y_sum.median(), outlet.y_sum.quantile(0.05), outlet.y_sum.quantile(0.95)),
           "raw values kept; y_sum provided; no normalisation applied at this stage")

    # ---- write -----------------------------------------------------------------------------
    exp.to_csv(os.path.join(out_dir, "experiments.csv"), index=False)
    d1.to_csv(os.path.join(out_dir, "activity_published.csv"), index=False)
    first = ["eid", "t", "t_s", "block"]
    inlet = inlet[first + [c for c in inlet.columns if c not in first]]
    inlet.to_parquet(os.path.join(out_dir, "inlet_clean.parquet"), index=False, compression="zstd")
    firsto = ["eid", "t", "t_s", "block", "t_quality", "t_logged"]
    outlet = outlet[firsto + [c for c in outlet.columns if c not in firsto]]
    outlet.to_csv(os.path.join(out_dir, "outlet_gc_clean.csv"), index=False)
    log = pd.DataFrame(DEFECTS)
    order = {"major": 0, "minor": 1, "info": 2}
    log = log.sort_values(["code", "where"], key=lambda s: s.map(order) if s.name == "severity" else s)
    log.to_csv(os.path.join(out_dir, "defects_log.csv"), index=False)
    acc.update(experiments=len(exp), defects_logged=len(log),
               inlet_columns=list(inlet.columns), outlet_columns=list(outlet.columns))
    with open(os.path.join(out_dir, "cleaning_summary.json"), "w") as fh:
        json.dump(acc, fh, indent=1)

    assert acc["inlet_raw"] == acc["inlet_clean"] + acc["inlet_empty_dropped"]
    assert acc["outlet_raw"] == acc["outlet_clean"]
    print(json.dumps({k: v for k, v in acc.items() if not k.endswith("columns")}, indent=1))
    print(log.groupby(["code", "severity"]).agg(entries=("count", "size"), rows=("count", "sum")).to_string())


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(sys.argv[1], sys.argv[2])
