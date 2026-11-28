# Project 5 — programme and decision rules

Written on 14 Nov 2026, after phase 0 and **before** any phase 1–4 result. Each rule below is fixed before the run it judges.

## Where the published work stands (numbers copied from the sources)

| Source | What it did | Published number |
|---|---|---|
| Kaps et al., *Computers & Chemical Engineering* 204 (2026) 109387 — same reactor, same data family | Dynamic mechanistic model and a hybrid (neural network for the reversible catalyst state), 44 experiments, stratified 80–20 split; activity fixed per experiment from a control run; irreversible deactivation not modelled | Test MAPE, all fitted species: **9.06** mechanistic, **8.49** hybrid. Test MAPE, methanol: **12.70** mechanistic, **10.00** hybrid |
| Kaps et al., *ChemCatChem* 18(2) (2026) e01403 — forced periodic operation | Prediction with one activity factor against the experiment | Productivity **494** predicted against **391 / 372 / 339** measured, mmol/(min·kg_cat); steady-state reference 375 |
| Prior Labs, TabPFN-2.5, arXiv:2511.08667 | Tabular foundation model, no tuning | 85 % win rate against default XGBoost on regression data sets (their benchmark) |
| ChemRxiv 10.26434/chemrxiv.15001058 (March 2026) | Thermodynamically consistent neural-network kinetics (neural ODE) for methanol synthesis and two other systems | method reference, no number on this data |

Both papers name the open problem this project works on: one activity factor is too coarse, and a deactivation model is missing.

## Benchmark and targets

1. **Trajectory benchmark (external, touched once at the end of phase 4):** time-resolved outlet prediction on held-out
   experiments, MAPE as in the C&CE paper. Target: methanol **≤ 10.00**, all four species **≤ 8.49**. The authors' exact
   split is in their repository; until phase 4 only our own leave-experiments-out folds are used.
2. **Forced periodic operation (external, touched once):** time-averaged methanol productivity of the periodic experiments,
   predicted without their control run. Target: error below the published gap of 26 % (494 against 391).
3. **Sensor benchmark (ours, phase 0):** activity of an experiment without its control run.
   Power law today: 3.43 % median / 5.67 % mean (27 experiments, one left out at a time) and 5.75 % / 7.51 %
   (25 experiments, charge never seen, one calibration run).

## Phases

**Phase 0 — done.** Cleaning, steady periods, activity, first sensor. Uses 105 period means out of 15,801 GC samples;
transients and 43.7 h of periodic operation unused. That is the largest gap.

**Phase 1 — the strongest steady-state rate model.** Families: power law (reference), mechanistic Langmuir–Hinshelwood
(Graaf form, refitted), quadratic response surface, Gaussian process (alone and on the power-law residual), boosted
and randomised trees, tabular foundation model (TabPFN, Colab only), simple ensemble. Data ideas: a second activity
reading from the water rate; training with the unsettled periods.
*Rule:* a model replaces the power law in the sensor only if its **mean** error is at least 10 % lower in **both**
tests (≤ 5.10 % and ≤ 6.76 %) and its worst case is not more than 5 points higher. Otherwise the power law stays and
the table is published as it is.

**Phase 2 — a dynamic model of the reactor and the catalyst state.** Well-mixed reactor balance with the published gas
volume, rate model from phase 1, one reversible state and one slow state for the catalyst; variants: mechanistic state,
neural differential equation, state estimation by an extended Kalman filter. Trained on whole experiments, including
transients. *Rule:* reported against our folds only: methanol trajectory MAPE and the periodic time-average; the state
model is kept only if it beats "activity fixed per experiment" on both.

**Phase 3 — what moves activity between experiments.** 54 transitions: idle days, hours on stream, last gas seen,
treatments, shutdowns. *Rule:* a model is kept only if it predicts the next control run better than holding the last
one (5.86 % median / 12.18 % mean) on charges it has not seen. The unlogged history sets a hard limit and is reported.

**Phase 4 — the final system, and the external benchmarks once.** Sensor + state estimator + ranges + envelope;
ablations; then the authors' split and the periodic experiments, one run, reported whatever comes out.

---

## Phase 1 — outcome (14 Nov 2026)

No model passed the rule; the power law stays. Table in `out/phase1_scores.csv`. The one change that moved the
unseen-charge error (7.51 % → 5.99 %) was more data in training, not a different model. TabPFN still to be run in Colab.

## Phase 2 — protocol, fixed before the run (14 Nov 2026)

**Model.** Well-mixed reactor at the logged temperature and pressure, published gas volume, ideal gas:
`n_gas · dy_i/dt = F_in·x_i − F_out·y_i + ν_i·m_cat·r`, one reaction for methanol (CO + 2 H2 → CH3OH), CO2 mixed but
not reacted, water not modelled. Rate = activity of the experiment (from its control run, as in the published work)
× the phase 1 power law evaluated at the gas in the reactor. Inputs are the inlet log only; a block that starts after
a logging pause is initialised from its first GC sample.

**Variants.**
- `steady` — no dynamics at all: the steady state of the current inlet at every instant.
- `mixing` — reactor mixing only, with one fitted effective-volume factor. **This is "activity fixed per experiment"
  and the baseline of the rule.**
- `lag_log`, `lag_linear` — the catalyst follows the gas with one time constant (in ln rate, or in rate).
- `lag_two_way` — different time constants when the rate rises and when it falls.
- `two_states` — a fast and a slow catalyst state.
- `lag_refit` — the best lag model with the kinetic parameters refitted on whole trajectories.
- `neural` — the lag replaced by a small neural network inside the differential equation.

**Data and folds.** The 57 experiments that have a control run; five folds by experiment, assigned in time order
inside each charge. Kinetics and dynamic parameters are fitted on the training experiments only.

**Scored samples.** GC samples with a logged timestamp and inlet data, feed containing both CO and CO2 at that moment,
measured methanol fraction at least 0.001. Compared quantity: methanol over nitrogen (the tracer ratio the rates were
built on).

**Numbers reported.**
1. Methanol trajectory MAPE and median error on the test experiments, pooled over folds.
2. Periodic operation: time-averaged methanol flow over the forcing interval of each periodic experiment, predicted
   against measured.
3. Dynamic sensor: the mean log gap between simulation and measurement over a window is, to first order, the error of
   an activity read from that window. Reported for the periodic interval and for all non-control samples.

**Rule.** A catalyst-state variant is kept only if, against `mixing`, it lowers **both** the trajectory MAPE and the
mean error of the periodic time-average by at least 10 % relative. Among variants that pass, the simplest is kept unless
a more complex one is another 10 % better on both. The published 10.00 (methanol, authors' split) and the 26 % gap
(494 against 391) are stated next to our numbers but are not on the same split; the authors' split is touched in phase 4.

**Correction made during the first pass, before any result was used (14 Nov 2026).** The first code interpolated the
activity between the first and the last control run of an experiment. That uses a later measurement, which the
published work does not; all variants now use the first control run only, fixed. The first-order lag variants were
seen to collapse to "no lag" on that first pass. One variant was added at this point, with the same rule:
`drift` — the activity itself moves slowly with the gas, `d ln(a)/dt = b0 + b1·ln(pCO/pCO2) + b2·(1000/T − 1.99)`,
pinned to the control-run value at the time of the control run. `mixing_refit` and `drift_refit` refit the kinetic
parameters on whole trajectories. Only `drift`, `drift_refit` and `neural` are catalyst-state variants; `mixing_refit`
is a data change and is reported separately.

**Second correction (14 Nov 2026), after the first full table.** The figure of one start-up showed the simulation
starting from the feed composition while the reactor still held inert gas. Every block is now initialised from its
first GC sample (which is then not scored), not only the blocks after a pause. All variants were run again; the rule
and the thresholds are unchanged and recomputed from the new `mixing` baseline.

## Phase 2 — outcome (14 Nov 2026)

12,742 scored GC samples, 57 experiments, five folds. Thresholds from the `mixing` baseline: trajectory MAPE ≤ 5.99,
periodic time-average error ≤ 3.61.

| Variant | Trajectory MAPE | Per experiment | Periodic average, mean error | Rule |
|---|---:|---:|---:|---|
| `steady` (no dynamics) | 20.75 | 27.84 | 5.14 | — |
| `mixing` (baseline) | 6.65 | 8.81 | 4.02 | — |
| `lag_log`, `lag_linear`, `lag_two_way` | 6.65 | 8.81 | 4.02 | no effect: the fitted time constant goes to its lower bound |
| `two_states` | 6.19 | 7.94 | 3.12 | fails (MAPE −7 %) |
| `drift` | 7.25 | 8.46 | 2.66 | fails (MAPE worse) |
| `drift_refit` | 8.68 | 5.97 | 3.32 | fails (MAPE worse) |
| `neural` | 8.84 | 13.10 | 2.41 | fails (MAPE worse) |
| `mixing_refit` (data change, not a catalyst-state variant) | **5.97** | **6.21** | **2.72** | passes both thresholds |

**No catalyst-state variant is kept.** The model carried forward is `mixing_refit`: reactor mixing with an effective
volume 1.54 times the published gas volume, and the power law refitted on whole trajectories.

Against the published work, not on the same split and for methanol only: 5.97 here against 10.00 (hybrid) and 12.70
(mechanistic) on the authors' split; periodic time-average within 2.7 % on nine experiments, where the published
prediction with an assumed activity was 26 % above the measurement. The authors' split is still untouched.

**Where the error is now** (`mixing_refit`): first 45 minutes of an experiment 8.3 %, other transients 7.7 %, settled
operation 5.0 %, periodic forcing 4.1 %. The worst experiments (060: 33 %, 019: 27 %, 038: 19 %, 037: 18 %) are the ones
whose activity changed by about 20 % between their own control runs. **The largest remaining gap is the activity
moving inside an experiment**, and phase 3 is aimed there first, then at the changes between experiments.

## Phase 3 — protocol, fixed before the run (14 Nov 2026)

Everything here is built on the phase 2 model `mixing_refit`, using only its predictions for experiments it was not
trained on. The gap `x = ln(measured / simulated)` is the model's reading of `ln(activity now / activity at the first
control run)`.

**Part A — following the activity inside an experiment.** At every scored GC sample, forecast the methanol
measurement 15, 30 and 60 minutes later (10, 20, 40 samples) as `simulated × exp(forecast of x)`. Methods:
- `open_loop` — no correction (this is phase 2);
- `last_gap` — the gap stays where it is now;
- `smoothed` — exponentially smoothed gap, one constant chosen on the training experiments;
- `trend` — smoothed level plus a damped trend, two constants chosen on the training experiments;
- `boosted` — gradient boosting on the recent gap history and the operating point, trained on the training experiments.
Same five folds as phase 2; at least five earlier samples are required before a forecast.
*Rule A:* a method is kept only if, at 30 minutes, its MAPE is at least 10 % below **both** `open_loop` and `last_gap`.
If only `last_gap` beats `open_loop`, the plain correction is kept and said to be all that is needed.

**Part B — the change from one experiment to the next.** 54 transitions; target: the first control run of the next
experiment. Methods:
- `hold` — the last control run of the previous experiment (5.86 % median / 12.18 % mean in phase 0, on 25 experiments);
- `sensor_end` — the activity the dynamic model reads in the last 30 minutes of the previous experiment (falls back
  to `hold` where there are fewer than five usable samples after the last control run);
- `ridge` and `boosted` — a model of `ln(next / last)` on idle days, hours run after the last control run, the activity
  level and the number of missing experiment numbers in between;
- `ridge_sensor` — the same with the sensor's end reading added.
Trained on the other catalyst charges, scored on the charge left out.
*Rule B:* a method is kept only if both its median and its mean error are below `hold` on the unseen charges.
The history between files is not logged; whatever error remains after the best method is reported as that limit.

## Phase 3 — outcome (14 Nov 2026)

**Part A — forecast of the methanol measurement inside an experiment** (57 experiments, five folds).

| Method | 15 min | 30 min | 60 min |
|---|---:|---:|---:|
| `open_loop` | 5.65 | 5.69 | 5.91 |
| `last_gap` | **2.42** | **3.22** | 4.36 |
| `smoothed` | 2.46 | 3.23 | 4.34 |
| `trend` | 2.48 | 3.26 | 4.35 |
| `boosted` | 3.11 | 3.88 | 4.26 |

*These Part A numbers use a symmetric error and were recomputed with the plain percentage error on 14 Nov 2026 —
see "Correction to the phase 3 table" under phase 4f. The verdict of rule A did not change.*

No method is 10 % below `last_gap` at 30 minutes, so by rule A **the plain correction is kept**: carry the present gap
forward. It cuts the 30-minute error from 5.69 to 3.22 (median error 4.38 → 1.06). It is worse than the open loop in
the two experiments that switch between a mixed feed and a single carbon source (038: 35 % against 18 %; 019: 23 %
against 18 %), and at 60 minutes its per-experiment mean is worse than the open loop (8.2 against 5.3).

**Part B — the first control run of the next experiment** (54 transitions, charge never seen).

| Method | Median | Mean | Within 10 % | Worst | Rule B |
|---|---:|---:|---:|---:|---|
| `hold` | 5.80 | 14.21 | 36 | 188 | — |
| `sensor_end` | 5.53 | 13.71 | 37 | 188 | passes |
| `ridge` | 6.03 | 10.19 | 34 | 45 | fails (median) |
| `boosted` | 5.35 | 11.08 | 40 | 84 | passes |
| `ridge_sensor` | **4.48** | **8.80** | 39 | 42 | passes, kept |

Only 23 of the 54 transitions have a sensor reading at the end of the previous experiment. What remains after the
best method, 4.5 % median and 8.8 % mean with 15 transitions still off by more than 10 %, is the part the files cannot
explain: what happened to the catalyst between experiments is not logged.

## Phase 4a — all four species: protocol, fixed before the run (14 Nov 2026)

**Why.** The published total (8.49) is over CH3OH, CO, CO2 and H2O. Phases 2 and 3 predict methanol only.

**Model.** The phase 2 reactor with six species and two reactions:
`CO + 2 H2 → CH3OH` (the refitted power law of phase 2) and `CO2 + H2 ⇌ CO + H2O` with
`r2 = activity · exp(w0 + wT·1000/T) · pCO2^α · pH2^β · (1 − Q/K)`, `K` from Graaf et al. (1986). Same activity and
same charge offsets for both reactions. Fitting in two stages on the training experiments of each fold: methanol
kinetics and mixing volume exactly as `mixing_refit`; then the four water-gas-shift parameters on the CO, CO2 and H2O
trajectories.

**Compared quantity.** Each species over nitrogen. The GC does not close its balances (phase 0), so one response
factor per species and charge is estimated on the training experiments and applied to the test experiments.

**Scored samples.** As in phase 2; a species is scored where its measured fraction is at least 0.001 (CH3OH, H2O) or
0.005 (CO, CO2). Total = plain mean of the four species MAPEs.

**Variants.** `methanol_only` (phase 2: CO2 inert, no water — its water error is 100 % by construction),
`two_reactions`, and `two_reactions + last gap` (the phase 3 correction, 30 minutes ahead, per species).

**Rule.** `two_reactions` is kept if its total is below `methanol_only` and its methanol MAPE is not more than 5 %
(relative) above `mixing_refit` on the same samples. Stated next to the result: total ≤ 8.49 and methanol ≤ 10.00 are
the published numbers on the authors' split. **That split is not available here** (their repository could not be
reached and has not been supplied), so the external benchmark stays untouched; the one experiment the paper names as
held out (MeOH_079) is reported separately.

**Correction during the first pass (14 Nov 2026).** With a free response factor for water the fit drove the shift
reaction to zero and let the factor absorb the scale. Water now has no response factor (like methanol); CO and CO2 keep
theirs. Rule unchanged.

**Second correction (14 Nov 2026).** The measured water is above what the shift reaction alone allows at these feeds
(its equilibrium water fraction is below 0.001 at the reference feed), so a model with methanol from CO only cannot make
it. One parameter was added: the share of the methanol made from CO2 (`CO2 + 3 H2 → CH3OH + H2O`), between 0 and 1,
fitted with the four shift parameters. Rule unchanged.

## Phase 4a — outcome (14 Nov 2026)

| Variant | CH3OH | CO | CO2 | H2O | Total |
|---|---:|---:|---:|---:|---:|
| `methanol_only` (phase 2) | 5.97 | 5.18 | 6.28 | 99.81 | 29.31 |
| `two_reactions` | 5.96 | 5.10 | 9.82 | 98.54 (median 52.6) | 29.85 |
| `two_reactions + last gap`, 30 minutes ahead | 2.96 | 2.52 | 2.34 | 25.25 (median 1.03) | 8.27 |

**`two_reactions` fails the rule and is not kept:** its total is not below `methanol_only`, CO2 gets worse and water is
predicted with a median error of 53 %. The fitted shift reaction went to its bounds (equilibrium at every instant),
which the data contradict: at the reference point the measured water is 2.6 to 3.5 times the shift-equilibrium value
and follows the activity (correlation 0.68 and 0.83 in the two large charges), with no offset under inert gas. Water is
a real signal that this model form cannot make.

**Against the published total of 8.49:** on three species (CH3OH, CO, CO2) the open-loop model is at 5.97 / 5.18 /
6.28; on water it has nothing usable, so the four-species target is **not met**. The 8.27 of the corrected forecast is
a different task (it sees measurements up to 30 minutes earlier) and is not a claim on that target. The authors' split
remains untouched; on MeOH_079, the experiment the paper names as held out: CH3OH 8.1, CO 6.0, CO2 11.6, H2O 51 %.

**Largest gap now: water.** Phase 4b: the three rates (methanol, water, CO2 consumption) measured directly in the
steady periods, a separate rate law for the CO route, the CO2 route and the shift reaction (Graaf / Vanden Bussche–Froment
structure), judged first on steady periods as phase 1 did for methanol, then put into the dynamic model.

## Phase 4b — water: protocol, fixed before the run (14 Nov 2026)

**Question.** Phase 4a assumed one activity factor for every reaction, as the published models do. At the reference
point the water fraction moved little while the methanol activity fell sevenfold. So: does the water rate follow the
methanol activity at all?

**Part 1 — steady periods** (the phase 1 modelling set; water rate = water flow by the nitrogen tracer / catalyst mass).
- `common_factor` — `ln(r_water / a) = power law(1/T, ln pCO, ln pCO2, ln pH2)`: the published assumption.
- `own_exponent` — `ln r_water = γ·ln a + power law`: water has its own dependence on the methanol activity.
- `relative_to_methanol` — `ln(r_water / r_methanol) = γ'·ln a + power law`.
- `boosted` — gradient boosting on the same inputs and `ln a`.
One offset per charge in every model. Tests as in phase 1: one experiment left out; charge never seen with one
calibration run. Scored on all periods of the held-out experiments, activity known.
*Rule 1:* `own_exponent` replaces `common_factor` only if its mean error is at least 10 % lower in both tests. Another
model replaces `own_exponent` only under the same condition against it.

**Part 2 — in the dynamic model.** Water enters as one net reaction `CO2 + H2 → CO + H2O` with the steady-state rate
law of part 1 (fitted on the training experiments of each fold, no trajectory refit); methanol exactly as phase 2.
Variants: `water_common_factor`, `water_own_exponent`. Scoring as in phase 4a.
*Rule 2:* a variant is kept if its four-species total is below `methanol_only` (29.31) and methanol is not more than
5 % (relative) above 5.97. The published total, 8.49 on the authors' split, is stated next to the result.

## Phase 4b — outcome (14 Nov 2026)

**Part 1 — water does not follow the methanol activity.** At the reference point, with the operating conditions fixed:
charge 5, 14 control runs, activity 0.17 to 0.56, water rate 1.34 to 1.66 mol/h/kg, exponent 0.08; charge 6, 41 control
runs, activity 0.14 to 1.00, water rate 2.41 to 3.69 mol/h/kg, exponent 0.22. Over all 105 steady periods the fitted
exponent is 0.06.

| Model of the water rate | One experiment out, median / mean | Charge never seen, median / mean | Rule 1 |
|---|---:|---:|---|
| `common_factor` (the published assumption) | 38.8 / 55.5 | 210 / 376 | — |
| `own_exponent` | **8.1 / 15.0** | **15.8 / 51.7** | passes, kept |
| `relative_to_methanol` | 9.6 / 15.4 | 21.2 / 45.7 | fails |
| `boosted` | 4.0 / 15.0 | 25.9 / 33.6 | fails (mean not 10 % lower when one experiment is left out) |

**Part 2 — in the dynamic model** (MAPE, five folds).

| Variant | CH3OH | CO | CO2 | H2O (median) | Total | Rule 2 |
|---|---:|---:|---:|---:|---:|---|
| `methanol_only` | 5.97 | 5.18 | 6.28 | 99.81 | 29.31 | — |
| `water_common_factor` | 6.20 | 3.37 | 8.80 | 71.55 (39.5) | 22.48 | passes |
| `water_own_exponent` | 6.16 | 3.38 | 7.31 | 40.38 (15.6) | **14.31** | passes, kept |

**Against the published total of 8.49: not met.** 14.31 here on our folds, open loop. Water is within 15 % in 30 of 57
experiments; the pooled figure is carried by a few experiments (026: 110 %, 036: 60 %, 024: 52 %, 079: 51 %).
With the phase 3 correction, 30 minutes ahead, the total is 4.49, which is a different task.

**Largest gap now:** water in the experiments away from the reference feed, and CO2 (7.3 %). The water law was fitted on
105 steady points only; phase 2 showed that refitting on whole trajectories is what moved methanol. Phase 4c does the
same for water and CO2, then assembles the final system. The authors' split is still untouched.

## Phase 4c — water and CO2 refitted on whole trajectories: protocol, fixed before the run (14 Nov 2026)

Decision by the owner: the authors' repository (their exact split) is fetched last, just before publication.

**Variants**, all starting from `water_own_exponent` of phase 4b, fitted on the training experiments of each fold with
equal weight per experiment and per species:
- `water_refit` — the water law (temperature slope, three orders, the activity exponent, one offset per charge) refitted
  on the H2O, CO2 and CO trajectories; methanol kinetics untouched.
- `joint_refit` — methanol kinetics, mixing volume and water law refitted together on all four species.

**Rule.** A variant is kept only if its four-species total is at least 10 % below `water_own_exponent`
(14.31 → 12.88 or less) and methanol is not more than 5 % (relative) above 5.97 (6.27 or less). If both pass, the simpler
one is kept unless `joint_refit` is another 10 % lower. The published 8.49 is stated next to the result.

## Phase 4c — outcome (14 Nov 2026)

| Variant | CH3OH | CO | CO2 | H2O (median; experiments within 15 %) | Total | Rule |
|---|---:|---:|---:|---:|---:|---|
| `water_own_exponent` (kept from 4b) | 6.16 | 3.38 | 7.31 | 40.38 (15.6; 30 of 57) | 14.31 | — |
| `water_refit` | 6.13 | 3.34 | 7.81 | 45.95 (15.1; 32 of 57) | 15.81 | fails |
| `joint_refit` | 9.57 | 2.26 | 7.80 | 40.76 (14.0; 37 of 57) | 15.10 | fails (total, and methanol 9.57 > 6.27) |

**Neither variant is kept.** Refitting on trajectories helped water in the typical experiment (per-experiment mean
19.7 → 16.5 → 14.8) but not the pooled number, and the joint fit paid for it with methanol.

**Why the pooled number does not move: one experiment.** MeOH_026, the 74-hour run, holds 2,838 of the 12,541 scored
water samples and runs at an operating point no other experiment has (half the flow, 30 % nitrogen). The model predicts
about twice the measured water there (0.0069 against 0.0032). As a diagnostic only, not a result: without that
experiment the totals are 9.44 (`water_own_exponent`) and 8.49 (`joint_refit`).

**What this points to.** At half the flow the gas stays twice as long, and the water is then closer to its shift
equilibrium; the water law has no reverse direction, so it cannot come down. Phase 4d: water as a source that follows the
methanol made from CO2, minus a shift term that pulls towards equilibrium, each with its own dependence on the activity.
Still not met: the published total of 8.49.

## Phase 4d — water set by the shift equilibrium: protocol, fixed before the run (14 Nov 2026)

**Reasoning before the run.** Three things seen so far say the same: the water rate barely depends on the activity
(exponent 0.06); its fitted activation energy is about zero and its orders (CO −0.8, CO2 +0.6, H2 +1.1 to +1.4) are
close to those of the shift equilibrium (−1, +1, +1); and at half the flow the rate law is wrong by a factor of two,
which is what happens if the *fraction*, not the *rate*, is what the gas fixes. The measured water sits at 2.6 to 3.5
times the equilibrium value, a roughly constant factor.

**Variants.** Methanol, CO and CO2 exactly as `methanol_only` (phase 2); only water changes, and it needs no rate law:
- `shift_equilibrium` — `y_H2O = κ · K(T) · y_CO2 · y_H2 / y_CO` on the simulated gas, with one constant κ per charge
  estimated on the training experiments (`K` from Graaf et al., 1986).
- `shift_equilibrium_relaxed` — the same with a fitted exponent on the equilibrium term and a fitted temperature slope
  (two more numbers, fitted on the training experiments).

**Rule.** A variant is kept only if its four-species total is at least 10 % below `water_own_exponent`
(14.31 → 12.88 or less); methanol is 5.97 by construction. The relaxed form replaces the plain one only if it is another
10 % lower. Stated next to the result: the published total of 8.49 on the authors' split, and the same total with
MeOH_026 left in, since no experiment is removed.

## Phase 4d — outcome (14 Nov 2026)

| Variant | CH3OH | CO | CO2 | H2O (median; experiments within 15 %) | Total | Rule |
|---|---:|---:|---:|---:|---:|---|
| `water_own_exponent` (4b) | 6.16 | 3.38 | 7.31 | 40.38 (15.6; 30 of 57) | 14.31 | — |
| `shift_equilibrium` | 5.97 | 5.18 | 6.28 | 34.31 (15.8; 15 of 57) | 12.93 | fails by 0.05 |
| `shift_equilibrium_relaxed` | 5.97 | 5.18 | 6.28 | 24.79 (18.0; 35 of 57) | **10.55** | passes, kept |

**Kept: `shift_equilibrium_relaxed`.** Total 10.55, down from 14.31; methanol untouched at 5.97.

**The reasoning was half right.** The plain equilibrium fixes MeOH_026 (water error 110 % → 9 %) but breaks the
experiments with a CO2-rich feed (024: 276 %, 054: 167 %, 019: 144 %, 079: 124 %): there the equilibrium water is far
above what is measured, so water is limited by the reaction rate, not by the equilibrium. On the steady periods
`ln(water) = 0.55 · ln(equilibrium water) + c`, not 1.0. The relaxed form (exponent 0.58) is a compromise between the
two regimes: no experiment above 46 % any more, but MeOH_026 is back at 46 %.

**Against the published total of 8.49: not met** (10.55, our folds, open loop, authors' split untouched).

**Largest gap now:** one law that is equilibrium-limited when the feed is CO-rich and rate-limited when it is CO2-rich.
That is a reversible shift reaction in the reactor balance, with the apparent equilibrium constant κ·K found here and
its own dependence on the activity found in 4b — the form phase 4a tried without those two pieces. Phase 4e.

## Phase 4e — a reversible shift reaction in the reactor balance: protocol, fixed before the run (14 Nov 2026)

**Model.** Methanol exactly as phase 2 (`mixing_refit`). Water from one reaction in the balance,
`CO2 + H2 ⇌ CO + H2O`, with
`r = a^γ · exp(w0 + wT·(1000/T − 1.99)) · pCO2^α · pH2^β · (1 − Q / (κ·K))`, `Q = pCO·pH2O / (pCO2·pH2)`:
fast kinetics give the apparent equilibrium of phase 4d, slow kinetics give a rate-limited water. One κ per charge.
Fitted on the H2O, CO2 and CO trajectories of the training experiments, equal weight per experiment; κ starts from the
phase 4d value, γ from 0.1.

**Variants.** `reversible_shift` (γ free) and, as the ablation of phase 4b's finding, `reversible_shift_common` (γ = 1,
the published assumption of one activity factor).

**Rule.** `reversible_shift` is kept only if its four-species total is at least 10 % below `shift_equilibrium_relaxed`
(10.55 → 9.50 or less) and methanol is not above 6.27. Stated next to the result: the published total of 8.49 on the
authors' split.

## Phase 4e — outcome (14 Nov 2026)

| Variant | CH3OH | CO | CO2 | H2O (median; experiments within 15 %) | Total | Rule |
|---|---:|---:|---:|---:|---:|---|
| `shift_equilibrium_relaxed` (4d) | 5.97 | 5.18 | 6.28 | 24.79 (18.0; 35 of 57) | 10.55 | — |
| `reversible_shift` | 6.09 | 3.16 | 6.32 | **11.22** (9.7; 48 of 57) | **6.70** | passes, kept |
| `reversible_shift_common` (γ = 1) | 6.10 | 3.17 | 6.46 | 12.42 (10.2; 49 of 57) | 7.04 | ablation |

**Kept: `reversible_shift`.** Open loop, inlet log only, activity from the first control run: total 6.70 over the
four species; water error down from 24.8 to 11.2, worst experiment 31 % (MeOH_079), MeOH_026 at 15.5 %.

**Against the published total of 8.49:** 6.70 here. Not the same split (the authors' split is fetched last, before
publication), and this model uses one fitted GC response factor per charge for CO and CO2 and one apparent
equilibrium constant per charge for water, estimated on the training experiments. On MeOH_079, the experiment the paper
names as held out: CH3OH 8.4, CO 5.1, CO2 11.6, H2O 31.3.

**What the ablation says.** With the reaction reversible, a common activity factor does almost as well (7.04 against
6.70): most of what phase 4b attributed to "water has its own activity" is the equilibrium limit. The fitted exponent
is 0.42, between the two. The fitted apparent equilibrium is 2.4 to 3.0 times the Graaf constant, and the fitted
temperature slope is negative (−51 kJ/mol): these are empirical numbers of this fit, not kinetic constants to quote.

**Next: phase 4f, the final system.** One model for the four species, the phase 3 correction on top, the activity
reading, the model between experiments, ranges and the envelope, with the ablations in one table. Then the authors'
repository and their split, once, as the last step before publication.

## Phase 4f — the final system: what is reported, fixed before the run (14 Nov 2026)

Nothing is selected or tuned in this phase. It assembles what the rules kept and measures three things that were
still missing for all four species, on the same five folds:
1. **Corrected forecast** at 15, 30 and 60 minutes: `reversible_shift` plus the phase 3 "last gap" correction.
2. **90 % ranges.** For each species the range is `prediction × exp(±q)`, with `q` the 90th percentile of the absolute
   log error on the experiments outside the scored fold, each experiment weighted equally. Reported: the share of
   scored samples inside the range (target 90 %) and the half-width.
3. **Envelope.** A scored sample is "outside" when its temperature, pressure, flow or one of its feed fractions
   (CO, CO2, H2) lies outside the range seen in the scored samples of the training folds. Reported: the share
   outside and the error inside against outside. If the error outside is not larger, that is said.

**Correction to the phase 3 table (14 Nov 2026).** Part A was computed with a symmetric error, `exp(|ln ratio|) − 1`,
while every trajectory number elsewhere is the plain percentage error. Recomputed with the plain error: open loop
5.27 / 5.31 / 5.51 and `last_gap` 2.22 / 2.96 / 4.02 at 15 / 30 / 60 minutes (median at 30 minutes 4.23 → 1.05).
Rule A comes out the same: nothing beats `last_gap` by 10 %. With this error the correction is worse than the open
loop in one experiment (038: 34.6 % against 18.0 %), not two.

## Phase 4f — outcome: the final system (14 Nov 2026)

12,742 scored GC samples, 57 experiments, five folds. Open loop = inlet log only, activity from the first control run.

| Species | Open loop | Forecast 15 min | 30 min | 60 min | 90 % range: covers / half-width |
|---|---:|---:|---:|---:|---:|
| CH3OH | 6.09 | 2.11 | 2.85 | 3.95 | 92.1 % / ±14.6 % |
| CO | 3.16 | 2.37 | 2.19 | 2.84 | 89.9 % / ±8.1 % |
| CO2 | 6.32 | 1.60 | 1.80 | 2.30 | 92.4 % / ±12.4 % |
| H2O | 11.22 | 4.05 | 5.37 | 8.15 | 88.6 % / ±20.1 % |
| **Mean of the four** | **6.70** | 2.53 | **3.05** | 4.31 | 90.7 % / ±13.8 % |

**Ranges.** Built without the scored fold, they cover 88.6 to 92.4 % of the samples (target 90 %). For the 30-minute
forecast: 87.4 to 92.2 %, half-widths ±5.4 to ±10.1 %.

**Envelope.** 156 scored samples (1.2 %) in 8 experiments lie outside what the training folds saw. Error outside
against inside: CH3OH 11.2 against 6.0, CO 5.4 against 3.1, H2O 56 against 10.9, and CO2 4.5 against 6.3 — larger for
three species, not for CO2. Too few samples to say more.

**The ladder** (CH3OH / four-species total): no dynamics 20.75 / — ; reactor mixing 6.65 / — ; kinetics refitted on
trajectories 5.97 / 29.31 ; water by a rate law 6.16 / 14.31 ; water from the shift equilibrium 5.97 / 10.55 ;
reversible shift reaction 6.09 / **6.70** ; with the last-gap correction at 30 minutes 2.85 / 3.05.

**Status against the targets.** Trajectory: 6.70 against the published 8.49 and methanol 6.09 against 10.00, on our
folds — the authors' split is the last step before publication, by the owner's decision. Periodic operation: 2.7 %
against the published 26 % gap, with a different activity input. Still open and reported as such: experiments that
switch to a single carbon source (038), the 15 of 54 transitions between experiments that stay off by more than 10 %,
and TabPFN, which needs the owner's login.

## External benchmark on the authors' split — protocol, fixed before the run (14 Nov 2026)

**Source of the split and of the metric.** The preprint of the paper (doi:10.20944/preprints202502.0422), whose test
numbers are the ones quoted from the journal version (9.06 / 8.49 total, 12.70 / 10.00 methanol). The authors' code
repository cannot be read from here, so three things are taken from the text and are stated as such.
- *Test (10):* MeOH_025, 027, 033, 041, 042, 044, 053, 054, 076, 079. *Training (34):* MeOH_019–024, 026, 028–032,
  034–040, 043, 045–052, 055, 073, 074, 077, 081, 083. (The text of the paper once calls 079 "neither training nor
  test", its tables list it as test; the tables are followed.)
- *Metric:* MAPE of the outlet mole fractions, per species over all points; "Total" is the mean over **six** species
  (CH3OH, CO, CO2, H2, H2O, N2) — checked: the six published test values of the hybrid model average to 8.49.

**Correction of an earlier comparison.** Phases 4a–4f compared our four-species mean with the published 8.49. That
figure is a six-species mean. The published four-species mean (CH3OH, CO, CO2, H2O) is 8.98 for the hybrid model and
9.80 for the mechanistic one, computed here from the published per-species values. Both totals are reported below.

**What is run.** The final system of phase 4f, unchanged in structure and fitting procedure, fitted once on the
authors' training experiments and scored once on their ten test experiments. No setting is chosen with the test
experiments. The code is debugged on a mock split inside the training experiments before the one real run.
The per-sample predictions are saved; if the repository later shows a different sample filter, the same saved
predictions are re-scored, nothing is refitted.

**Departures that cannot be avoided, declared.**
1. MeOH_081 is not in the public dataset. MeOH_020, 021, 022, 028, 029 have no control run and no published activity
   value, so the system has no activity input for them. Training therefore uses 28 of the 34 experiments — fewer
   data than the authors had, never more.
2. Two test experiments have no control run of their own. MeOH_042: the activity value published with the dataset.
   MeOH_041: the value of the last control run before it in the same charge (the "hold" rule of phase 3).
3. Which GC samples the authors score is not in the text. Two masks are reported: **(i)** ours, as in every phase
   (CO and CO2 both in the feed, species above its floor, first sample of a block excluded); **(ii)** wide: every
   valid GC sample except the first of a block, species above its floor.
4. The denominator of the published MAPE is written with a hat whose meaning is not defined. Main table: the
   measurement in the denominator; the other reading is in the score file.

**Rows.**
- `no_measurement_model`: the simulated mole fractions as they are.
- `as_built`: the CO and CO2 response factors of the final system, nothing else.
- `with_measurement_model`: the final system expressed in mole fractions. It predicts ratios to N2, so one factor per
  charge for N2 and one for H2 are added, fitted on the training experiments the same way as the CO and CO2 factors.

**Rule.** "Lower error than the published models on the authors' split" is stated only if `with_measurement_model`
has six-species total ≤ 8.49 **and** methanol ≤ 10.00 under **both** masks. If it holds under one mask only, the
statement is "depends on which samples are scored". If `no_measurement_model` is above 8.49 while the full row is
below, the write-up says that the margin comes from modelling the GC bias and not from the kinetics alone.
Also reported: the four-species mean against 8.98, the per-experiment table, and the result without 041 and 042.

## External benchmark — outcome (14 Nov 2026)

One real run (a first launch crashed in the compiled-code cache before any model was fitted; nothing was seen).
Training: 28 experiments. Test: 10 experiments, 2,549 methanol samples under mask (i), 2,638 under mask (ii).

| Test MAPE, % | CH3OH | CO | CO2 | H2 | H2O | N2 | Six | Four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published, mechanistic | 12.70 | 8.72 | 6.79 | 6.45 | 11.00 | 8.75 | 9.06 | 9.80 |
| Published, hybrid | 10.00 | 9.05 | 6.68 | 6.33 | 10.20 | 8.65 | 8.49 | 8.98 |
| `with_measurement_model`, mask (i) | 6.86 | 3.15 | 6.16 | 1.27 | 12.76 | 3.34 | **5.59** | 7.23 |
| `with_measurement_model`, mask (ii) | 7.73 | 5.38 | 6.28 | 1.57 | 13.64 | 3.42 | **6.34** | 8.26 |
| `as_built`, mask (i) | 10.23 | 11.33 | 10.00 | 3.27 | 13.64 | 10.90 | 9.89 | 11.30 |
| `no_measurement_model`, mask (i) | 10.23 | 10.43 | 9.08 | 3.27 | 13.64 | 10.90 | 9.59 | 10.85 |
| `no_measurement_model`, mask (ii) | 10.81 | 11.83 | 9.28 | 3.52 | 14.13 | 10.87 | 10.07 | 11.51 |

**Rule: passed** — total ≤ 8.49 and methanol ≤ 10.00 under both masks.
**And the second clause of the rule applies:** `no_measurement_model` is above 8.49 (9.59 and 10.07), so the margin
comes from modelling the GC bias and not from the kinetics alone. Of the 2.90 points between 8.49 and 5.59, 1.73 are
N2 and H2 (fitted factors: N2 read 1.11 times the simulated fraction in both charges, H2 0.98 and 0.96) and 1.17 are
the four reacting species.

**Where this system loses:** water, 12.76 against 10.20 (hybrid) and 11.00 (mechanistic). Per experiment (mask i,
six-species total): 025 5.2, 027 5.2, 033 3.0, 041 7.1, 042 4.3, 044 4.3, 053 5.0, 054 6.3, 076 4.2, 079 9.8
(water 30 % in 079). Without 041 and 042, which have no control run: 5.63 / 6.48.

**Other reading of the denominator** (model value): 6.08 with mask (i); 12.92 with mask (ii), from CO2 at 44 % in
CO-only feed periods where the model predicts almost no CO2. Under that reading and that mask the total is above
the published one.

**What is still not verified:** the split and the metric come from the paper's text and tables; the authors' sample
filter and preprocessing are in their repository, which has not been read. The predictions are frozen in
`benchmark_samples.pkl`; re-scoring them with the authors' filter is the only thing that may still be done with this
test set. Nothing is tuned after this run.

**Largest gap now: water.** Any further work on water is developed on the internal folds only.

## Phase 4g — water: plan, fixed before any run (14 Nov 2026)

**Gap attacked.** Water is the one species where this system is worse than the published models on their split
(12.76 against 10.20 and 11.00), and the worst of the four on the internal folds (11.22).

**Development set.** The ten test experiments of the published split are removed from everything in this phase:
diagnosis, fitting, selection. Development = the remaining scored experiments, five folds by time order within a
charge as before. The baseline (`reversible_shift`) is recomputed on these folds; that number is the reference.

**Step 1 — diagnosis, no rule.** Where the water error is: per-experiment bias against scatter inside an experiment,
by regime (first 45 minutes, periodic, settled, other transients), and against activity, temperature, pressure, feed
composition, flow and charge.

**Step 2 — candidates, each a single change to the final model.** The list is closed after step 1 and before step 2;
anything dropped or added then is recorded with its reason.
- `co2_path`: a share of the methanol is made from CO2 and releases water (one parameter).
- `kappa_temperature`: the apparent equilibrium constant gets its own temperature slope (one parameter).
- `kappa_activity`: the apparent equilibrium constant depends on the activity (one parameter).
- `water_holdup`: water is stored on the catalyst and released, a first-order lag on water only (one time constant).
- `water_inhibition`: the shift rate is divided by (1 + K·p_H2O) (one parameter).
- `residual_ml`: gradient boosting on the log error of water, trained on the training folds, features = operating
  conditions, activity and the simulated composition; clipped to the range seen in training.
- `combined`: the candidates that pass alone, together.

**Rule.** A candidate is kept only if, on the development folds, pooled water MAPE is at least 10 % below the
baseline **and** methanol MAPE is not more than 3 % above the baseline **and** the number of experiments with water
within 15 % does not fall. Six candidates are tried on the same folds, so the winner's number is optimistic; that is
said next to it.

**The published split.** It has been touched once (5.59). If a candidate is kept, the benchmark is run a second
time with the new system, once, and both runs are reported side by side with their order. If none is kept, the
benchmark is not run again.

### Phase 4g, step 1 — diagnosis (49 development experiments, 10,429 water samples, predictions of phase 4e)

- Pooled water MAPE 10.59. **With each experiment's own mean offset removed it would be 5.03**: half of the error is
  one constant offset per experiment (standard deviation 0.08 in the logarithm); the scatter inside an experiment is
  smaller (median 0.07).
- The offset does not follow the operating conditions (rank correlation with activity, temperature, pressure, flow,
  feed composition all below 0.3) and does not follow the offsets of methanol, CO or CO2 in the same experiment.
- **It follows the calendar.** In charge 6: July–August about +0.01, mid-September to mid-October about −0.07, from
  19 November about +0.14. The CO2 offset also steps, between 12 August and 18 September (−0.06 → +0.08).
  The constant response factor per charge of the final system cannot follow that. Whether it is the GC calibration
  or the catalyst cannot be told from these files.
- One experiment (026: 74 hours, half flow, 30 bar) holds 27 % of the samples and 40 % of the pooled error, with a
  steady +14 % from its second hour on.
- Regimes after removing the offset: first 45 minutes 7.4, periodic 7.4, control runs 5.1, other 3.8.

**Candidates added after the diagnosis, for the reason above** (they change what the model is allowed to use, so
they are reported under their own heading):
- `local_factor_past`: a water factor equal to the mean offset of the three training experiments of the same charge
  that ended most recently before the experiment. Uses earlier measurements only — what a running plant has.
- `local_factor_both`: the three nearest training experiments in calendar time, before or after. This is what a
  random split gives every model.
- `local_factor_both_all`: the same for CO and CO2 as well (reported; the rule is on water).
K = 3 is fixed here and not tuned. No candidate is dropped.

### Phase 4g, step 2 — outcome on the development folds (49 experiments, 10,429 water samples)

| Candidate | Water MAPE | Change | Median | Mean per experiment | Within 15 % | Water without 026 | CO2 | Total | Rule |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 10.75 | — | 9.19 | 8.49 | 44 of 49 | 8.65 | 6.57 | 6.65 | |
| `co2_path` | 10.76 | +0.1 % | 9.18 | 8.49 | 44 | 8.65 | 6.57 | 6.65 | fails |
| `kappa_temperature` | 10.42 | −3.1 % | 9.09 | 7.93 | 46 | 8.31 | 6.56 | 6.56 | fails |
| `kappa_activity` | 10.01 | −6.9 % | 9.91 | 8.24 | 46 | 8.93 | 6.54 | 6.44 | fails |
| `water_holdup` | 11.31 | +5.2 % | 9.62 | 8.89 | 44 | 9.13 | 6.60 | 6.81 | fails |
| `water_inhibition` | 11.24 | +4.5 % | 10.07 | 8.95 | 45 | 9.31 | 6.59 | 6.79 | fails |
| `residual_ml` | 12.35 | +14.8 % | 5.46 | 5.59 | 47 | 5.28 | 6.57 | 7.04 | fails |
| `local_factor_past` | 9.07 | −15.7 % | 9.36 | 7.43 | 45 | 8.00 | 6.57 | 6.23 | **passes** |
| `local_factor_both` | 8.74 | −18.7 % | 9.14 | 7.01 | 47 | 7.54 | 6.57 | 6.14 | **passes** |
| `local_factor_both_all` | 8.74 | −18.7 % | 9.14 | 7.01 | 47 | 7.54 | 4.96 | **5.75** | **passes** |

Methanol stays at 6.01 in every row. Fitted extra parameters (median over folds): CO2 share of methanol 0.00, slope of
the apparent equilibrium 5.3, its power in the activity −0.22, water hold-up time 18 seconds, inhibition 1.3 per bar.

- **No change to the physics passes.** The best one (apparent equilibrium depending on the activity) gains 7 %.
- **Gradient boosting fails the rule as written and the reason is one experiment.** It halves the error of the
  typical experiment (median 9.2 → 5.5, mean per experiment 8.5 → 5.6) and makes the long experiment at an operating
  point nobody else has much worse, so the pooled number rises. It is not kept. Its gain most likely comes from the
  activity, which falls with calendar time inside a charge and so stands in for the date.
- **The calendar-local factor passes**, in both forms. Using earlier experiments only: 10.75 → 9.07. Using
  neighbours on both sides: 8.74; with the same treatment of CO and CO2, CO2 falls from 6.57 to 4.96 and the
  four-species total from 6.65 to 5.75.
- Nine candidates were tried on the same folds; the winner's number is optimistic by an unknown amount.
- `combined`: the two passing candidates are two forms of one idea, so there is nothing to combine.

**What is kept.** `local_factor_past` for anything said about a running plant (it uses the past only).
`local_factor_both_all` where the split itself hands the model later experiments, as a random split does.
This is a measurement model, not chemistry: it says the instrument or the catalyst moved between experiments, and
it needs gas analyses from neighbouring experiments.

### Second run on the published split — protocol, fixed before the run

One run. Same 28 training and 10 test experiments, same fitted model as the first run (the first-run row must come
out again at 5.59 / 6.34, as a check). Offsets are computed on the training experiments only.
- **Headline of the second run:** `local_factor_both_all` on top of `with_measurement_model`.
- **Beside it:** `local_factor_past` (water only), the form a running plant can use.
- Both runs are reported with their order: first run 5.59 (water 12.76); second run whatever it gives. If water on
  the published split does not improve, that is what is written. Nothing is changed after this run.

### Second run on the published split — outcome (14 Nov 2026). This test set is now closed.

The first-run row came out again at 5.59 / 6.34, as it must.

| Test MAPE, %, mask (i) | CH3OH | CO | CO2 | H2 | H2O | N2 | Six | Four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First run | 6.86 | 3.15 | 6.16 | 1.27 | 12.76 | 3.34 | 5.59 | 7.23 |
| Second run, `local_factor_past` (water) | 6.86 | 3.15 | 6.16 | 1.27 | 12.69 | 3.34 | 5.58 | 7.22 |
| Second run, `local_factor_both_all` | 6.86 | 3.00 | 6.24 | 1.27 | 12.29 | 3.34 | 5.50 | 7.10 |
| Published, hybrid | 10.00 | 9.05 | 6.68 | 6.33 | 10.20 | 8.65 | 8.49 | 8.98 |

Mask (ii): 6.34 → 6.36 (past) and 6.27 (both); water 13.64 → 13.77 and 13.17.

**The gain seen on the development folds did not carry over.** Water moved from 12.76 to 12.29 at best and stays
worse than both published models (10.20 and 11.00). On this split the neighbouring training experiments have
offsets close to zero (between −0.03 and +0.05), so there is little to correct; the development folds contain the
later experiments (September to December 2024), where the offsets are large, and the published split has almost none
of them. One test experiment, 079, is at 30 % in every row. Its error changes sign inside the experiment (mean −13 % in the
logarithm against a mean absolute error of 30 %), so no constant factor can remove it; without it the water error of
the first run is 10.4.

**Verdict of phase 4g.** The calendar-local factor is kept as an option of the tracking layer, with its measured
range of validity: it helps where consecutive experiments share an offset, and does nothing where they do not.
The water error of this system on the published split is 12.3 to 12.8 against 10.2 published; that gap is not closed
and the published test set is not used again.

## Phase 4h — gradient boosting on the water error, with a guard: plan fixed before the run (14 Nov 2026)

**Status of this phase: exploratory.** The idea comes from the outcome of phase 4g (boosting halves the typical
error and breaks one experiment), so it was designed after seeing results on these same folds. Its numbers are
optimistic by construction, and the published test set is closed, so there is no clean check left in this dataset.

**Gap attacked.** Experiments whose operating point no other experiment has (026 on the development folds).

**Same development set and folds as phase 4g** (49 experiments; the ten published test experiments are not used).
The boosting model, its settings and its seed are those of phase 4g, unchanged. The check rows `baseline`,
`residual_ml` and `local_factor_past` must come out at 10.75, 12.35 and 9.07.

**Candidates** — what differs is only where the correction is applied:
- `ml_guard_range`: applied only where temperature, pressure, flow and the three feed fractions are each inside the
  range of the training folds (the envelope check of phase 4f). Elsewhere: the physical model alone.
- `ml_guard_distance`: applied only where the distance to the nearest training sample, in those six operating
  variables scaled by their training standard deviation, is below a threshold. The threshold is the 95th percentile
  of the same distance computed inside the training folds from each experiment to all the others, every experiment
  weighing the same. Elsewhere: the physical model alone.
- `ml_guard_distance_else_local`: as above, and outside the guard the factor of `local_factor_past`.
- `ml_no_activity` and `ml_no_activity_guard_distance`: the boosting without the activity among its inputs. This
  tests the statement of phase 4g that the gain comes from the activity standing in for the date.

**Rule.** A candidate is kept only if pooled water MAPE is at least 10 % below the baseline **and** below
`local_factor_past` (the simple rule it has to beat) **and** the number of experiments with water within 15 % does
not fall below the baseline's. Methanol, CO and CO2 are not touched by these candidates. No run on the published
split follows, whatever the outcome.

### Phase 4h — outcome (exploratory; 49 development experiments, 10,429 water samples)

Check rows reproduced: `baseline` 10.75, `residual_ml` 12.35, `local_factor_past` 9.07.

| Candidate | Water MAPE | Change | Median | Mean per experiment | Within 15 % | Without 026 | Rule |
|---|---:|---:|---:|---:|---:|---:|---|
| `baseline` | 10.75 | — | 9.19 | 8.49 | 44 of 49 | 8.65 | |
| `local_factor_past` (the simple rule) | 9.07 | −15.7 % | 9.36 | 7.43 | 45 | 8.00 | |
| `residual_ml`, no guard | 12.35 | +14.8 % | 5.46 | 5.59 | 47 | 5.28 | |
| `ml_guard_range` | 8.40 | −21.9 % | 5.47 | 5.31 | 47 | 5.31 | passes |
| `ml_guard_distance` | 8.47 | −21.3 % | 5.79 | 5.37 | 47 | 5.40 | passes |
| `ml_guard_distance_else_local` | **7.21** | −33.0 % | 5.81 | 5.30 | 48 | 5.44 | passes |
| `ml_no_activity`, no guard | 13.40 | +24.6 % | 5.52 | 5.63 | 48 | 5.04 | |
| `ml_no_activity_guard_distance` | 8.28 | −23.0 % | 5.72 | 5.29 | 48 | 5.12 | passes |

- **What the guard does is switch the correction off in one experiment.** The range guard leaves 25.7 % of the
  samples uncorrected, the distance guard 28.1 %; 2,626 of them are experiment 026 in both. Water in 026: 16.4
  without correction, 31.2 with the unguarded boosting, 16.7 with a guard, 11.9 with the factor of the previous
  experiments.
- **Inside the guard** the boosting takes water from 8.5 to 5.3; outside, the previous-experiment factor
  takes it from 16.5 to 12.0.
- **A statement of phase 4g is withdrawn.** It said the boosting probably gains through the activity standing in for
  the date. Without the activity among its inputs the guarded result is 8.28 against 8.47 with it. The gain comes
  from the operating conditions and the simulated composition.
- With `ml_guard_distance_else_local` the four-species total on these folds is 5.76 (methanol 6.01, CO 3.25,
  CO2 6.57, water 7.21).

**How far this can be trusted.** The guard was designed after seeing that one experiment breaks the boosting, and it
is judged on the folds where that was seen. The published test set is closed. So 7.21 is an upper bound on what
has been shown, not a tested number; a clean test needs experiments that are not in this dataset. It is kept in the
repository as an optional layer, labelled exploratory, and it is not part of the benchmarked system.

## Phase 4i — the guarded correction on methanol, CO and CO2: plan fixed before the run (14 Nov 2026)

**Gap attacked.** After water, the largest open-loop errors on the development folds are CO2 (6.57) and methanol
(6.01); CO is at 3.25.

**What is run.** The method of phase 4h, frozen: same boosting settings and seed, same inputs, same distance guard
and threshold rule, same 49 development experiments and folds. Nothing is tuned. One model per species, trained on
the logarithm of measured over simulated in the training folds. Water is run again as a check and must come out at
8.47 (`ml_guard`) and 7.21 (`ml_guard_else_simple`).

**Rows, per species.**
- `baseline`: the final system.
- `simple_rule`: for CO, CO2 and water, the response factor taken from the three previous training experiments of
  the charge (`local_factor_past`). For methanol there is no such rule: its scale is already set by the control run
  of the experiment itself, so the simple rule is the baseline.
- `ml_no_guard`, `ml_guard`, `ml_guard_else_simple`.

**Rule, per species.** The correction is kept for a species only if its pooled MAPE is at least 10 % below the
baseline **and** below `simple_rule` **and** the number of experiments within 10 % (15 % for water) does not fall
below the baseline's. A species that fails keeps its baseline or its simple rule, whichever the numbers support.

**How far it can be trusted.** The method was fixed before these three species were looked at with it, which is
better than phase 4h. It is still judged on folds used many times and there is no unused test set. The published
split stays closed.

### Phase 4i — outcome (49 development experiments)

Check: water came out again at 8.47 and 7.21.

| Species | `baseline` | `simple_rule` | `ml_no_guard` | `ml_guard` | Change | Experiments within 10 % (water 15 %) | Rule |
|---|---:|---:|---:|---:|---:|---|---|
| CH3OH | 6.01 | 6.01 | 12.61 | 5.81 | −3.4 % | 42 → 41 of 49 | **fails** |
| CO | 3.25 | 3.26 | 2.76 | 1.90 | −41.7 % | 49 → 49 | passes |
| CO2 | 6.57 | 5.48 | 3.86 | 4.05 | −38.3 % | 27 → 45 | passes |
| H2O | 10.75 | 9.07 | 12.35 | 8.47 | −21.3 % | 44 → 47 | passes |

`ml_guard_else_simple`: CH3OH 5.81, CO 1.91, CO2 5.22, H2O 7.21.

- **Methanol: negative result.** With the guard the correction gains 3.4 % and loses one experiment; without the
  guard the error doubles (12.61; experiment 026 at 30 %). Phases 1, 2 and 4i have now each tried to improve on the
  power law with the activity from the control run, and none passed. Methanol stays at 6.01.
- **CO and CO2: the correction is kept.** CO2 is where it matters: the experiments within 10 % go from 27 to 45.
  For CO the previous-experiment factor does nothing (3.26), for CO2 it does less than the boosting (5.48).
- Outside the guard the previous-experiment factor helps water (16.5 → 12.0) and hurts CO2 (5.22 against 4.05), so
  it is used for water only. That choice is made after seeing both rows.
- **Diagnostic added after the first run, no rule:** the same correction without the activity among its inputs
  gives CH3OH 5.66, CO 1.86, CO2 3.97, H2O 8.28. The gain is not the activity standing in for the date.
  What cannot be separated in these data: the experiments of September and October 2024 differ from the others both
  in date and in the way they were operated.

**Four-species total on the development folds.** Final system 6.65. With methanol at its baseline and `ml_guard`
on the other three: 5.11. With the previous-experiment factor for water outside the guard: 4.79 (one choice made
after seeing the rows).

**Trust.** Method frozen before these species were run with it; folds used many times; no unused test set.
The corrections are a layer on top of the benchmarked system and are reported separately from it.

### State of the programme after phase 4i

| | Benchmarked system (phase 4f) | With the correction layer (4g–4i), development folds |
|---|---:|---:|
| CH3OH | 6.01 | 6.01 |
| CO | 3.25 | 1.90 |
| CO2 | 6.57 | 4.05 |
| H2O | 10.75 | 7.21 |
| Four-species total | 6.65 | 4.79 |

Open, with the reason each stays open:
- Water on the published split (12.3–12.8 against 10.2): the test set is closed.
- Operating points only one experiment has (026, 079): nothing in this dataset to learn them from.
- Methanol at 6.0: three phases failed to improve it; the 15 of 54 transitions between experiments off by more than
  10 % and the first 45 minutes of an experiment are where it sits.
- TabPFN and the authors' sample filter: both need the owner (a login, a download).

## Working through the open list (14 Nov 2026)

### Methanol at 6.0 — where it sits (diagnosis on the 49 development experiments, 10,559 samples, final system)

- With each experiment's mean offset removed the pooled error would be 4.15 (water: 10.6 → 5.0). The offset has a
  standard deviation of 0.056 in the logarithm and does not follow the activity or the previous experiment.
- **The error grows with the age of the control run.** By time since the start of the experiment: 3.5 between
  45 minutes and 2 hours, 5.3 at 2–4 hours, 7.6 at 4–8 hours, 8.4 at 8–16 hours.
- **The control runs say why.** Twelve experiments have a second control run, a median of 4.6 hours after the
  first. The activity it gives differs from the first by 9.0 % on average (median 6.7 %), up in some experiments and
  down in others (mean signed change −2.6 %). Inside those later control runs the model, which still carries the
  first value, is off by 13.9 %; inside the first control run of an experiment it is off by 4.7 %.
- It is not the instrument: two successive GC samples of methanol differ by a median of 0.10 %.
- Start-up outside control runs is at 29 % but is 75 samples.

**Reading.** The open-loop methanol number is limited by the activity moving after it was read, by an amount and in a
direction that the feed log does not give away: phase 2 tried seven catalyst-state models for exactly this and none
passed, and twelve repeated control runs are too few to fit one on. The 6.0 is therefore the price of an activity
reading that is hours old, not a kinetics problem; the part of the system that answers it is the feedback layer
(2.9 % thirty minutes ahead). No further methanol phase is planned on this dataset.

### Phase 4j — TabPFN as the corrector: plan fixed before the run (needs the owner's Hugging Face login)

The tabular foundation model is the one idea family not yet measured. It is tried where machine learning has a
place in this system: as the corrector of phase 4i, in place of gradient boosting. Same development folds, same
inputs, same distance guard. TabPFN is used with its default settings, the version the installed package downloads.
- It takes no sample weights, so its training table is capped at 300 rows per experiment, drawn with a fixed seed.
  Control row `boosting_capped_guard`: gradient boosting on the same capped table, to separate the model from the cap.
- **Rule, per species.** TabPFN replaces boosting only if its guarded pooled MAPE is at least 10 % below
  `boosting_guard` (the row of phase 4i) and the number of experiments within 10 % (15 % for water) does not fall.
  For methanol, where boosting failed, it is kept only if it is at least 10 % below the baseline.
- In the same notebook, the TabPFN row of phase 1 (rate model of the activity sensor) under the phase 1 rule.
- The published split stays closed.

**Phase 4j, state:** script and notebook ready and tested here up to the point where the gated weights are needed.
Its control rows: `boosting_guard` reproduces phase 4i (5.81 / 1.90 / 4.05 / 8.47); `boosting_capped_guard` gives
5.70 / 1.87 / 3.85 / 8.24, so the cap of 300 rows per experiment costs nothing. The TabPFN rows wait for the owner.

### The final-system table with the correction layer (development folds, 49 experiments)

Layer as kept in phase 4i: methanol unchanged; CO and CO2 guarded boosting; water guarded boosting with the
previous-experiment factor outside the guard. Nothing selected here.

| | Open loop | Forecast 15 min | 30 min | 60 min | 90 % range: covers / half-width |
|---|---:|---:|---:|---:|---:|
| Benchmarked system, mean of four | 6.65 | 2.25 | 2.38 | 3.39 | 90.2 % / ±13.4 % |
| With the layer, mean of four | 4.79 | 1.68 | 2.04 | 2.69 | 90.1 % / ±10.8 % |
| CH3OH | 6.01 → 6.01 | 2.02 → 2.02 | 2.65 → 2.65 | 3.66 → 3.66 | 92.6 % / ±15.5 % (unchanged) |
| CO | 3.25 → 1.90 | 2.27 → 1.27 | 1.99 → 1.37 | 2.68 → 1.55 | 90.1 % / ±8.4 % → 92.7 % / ±4.9 % |
| CO2 | 6.57 → 4.05 | 1.52 → 1.59 | 1.60 → 1.83 | 2.12 → 2.40 | 93.8 % / ±12.5 % → 91.5 % / ±9.9 % |
| H2O | 10.75 → 7.21 | 3.19 → 1.85 | 3.29 → 2.30 | 5.10 → 3.15 | 84.4 % / ±17.3 % → 83.6 % / ±12.9 % |

- The layer also helps the short forecast for CO and water; for CO2 the forecast gets slightly worse (1.60 → 1.83 at
  30 minutes) although its open loop improves: the feedback already removed that error and the correction adds its
  own noise.
- **The water range covers 84 %, not 90 %**, with and without the layer. The ranges of the other three hold.

**Phase 4j, first attempt by the owner in Colab (14 Nov 2026): TabPFN did not run.** The notebook sent him to
Hugging Face; the package version Colab installs takes the licence acceptance and an API key from Prior Labs
(`TABPFN_TOKEN`). The notebook was wrong and is corrected; the error message is now printed in full.
The same run showed that the control rows depend slightly on library versions: `baseline` is identical in Colab
(6.01 / 3.25 / 6.57 / 10.75); `boosting_guard` came out at 5.72 / 1.89 / 4.04 / 8.43 against 5.81 / 1.90 / 4.05 / 8.47
here. No verdict of phase 4i changes with the Colab numbers (methanol −4.8 %, still below the 10 % required).
The TabPFN weights carry a non-commercial licence; whether this project's use fits it is the owner's reading to make.

## Re-scoring the frozen predictions with the authors' own filter — protocol, written before computing (14 Nov 2026)

The owner downloaded the authors' repository. Read from its code (`scripts/data_loading.jl`, `src/utils.jl`,
`src/evaluation.jl`, `scripts/evaluate_results.jl`, `data/exp_pro/dataset_description.csv`):
- **The split used here was the right one.** Test = MeOH_025, 027, 033, 041, 042, 044, 053, 054, 076, 079;
  training = the 33 flagged experiments plus MeOH_083.
- **Their measured values are not the raw GC fractions.** Negative values are set to zero and each GC sample is
  divided by the sum of its six fractions.
- **Their samples.** The first 19 GC samples of every experiment are dropped; MeOH_027 is cut at 19,700 s and
  MeOH_044 at 15,102 s after that point; samples with a missing value are dropped; everything else is scored,
  whatever the feed.
- **Their error.** 100 · |predicted − measured| / (measured + 0.001), on mole fractions, averaged over all points of
  all test experiments per species; the total is the mean of the six.
- **Their activity input** is a fixed table. It has values the public dataset does not give (MeOH_020, 021, 022,
  028, 029 and 041, the last marked as interpolated between its neighbours).

**What is done.** Nothing is refitted. The predictions saved by the first and second runs are scored again with
the authors' samples and error. The predicted GC fractions are put through the same normalisation as the measured
ones (divided by their sum). Samples for which no prediction was saved are counted and reported.
**The rule is the one of the first run**: six-species total ≤ 8.49 and methanol ≤ 10.00 for `with_measurement_model`.
This re-scoring is the number that is comparable with the published table; it replaces 5.59 as the headline,
whichever way it moves.
**What still differs and cannot be changed now:** this system was trained on 28 of their 34 training experiments and
used its own activity values (for 041, the value of the previous experiment instead of their interpolation).

### Re-scoring — outcome (14 Nov 2026)

The authors score 2,193 samples in the ten test experiments; a prediction was saved for 2,165 of them (98.7 %; 22 of
the 28 missing ones are in MeOH_042).

| Test MAPE, %, authors' samples and error | CH3OH | CO | CO2 | H2 | H2O | N2 | Six | Four |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published, mechanistic | 12.70 | 8.72 | 6.79 | 6.45 | 11.00 | 8.75 | 9.06 | 9.80 |
| Published, hybrid | 10.00 | 9.05 | 6.68 | 6.33 | 10.20 | 8.65 | 8.49 | 8.98 |
| First run, `no_measurement_model` | 9.59 | 9.58 | 6.97 | 6.69 | 10.17 | 8.74 | 8.62 | 9.07 |
| First run, `with_measurement_model` (the benchmarked system) | 7.87 | 5.00 | 6.66 | 1.57 | 10.48 | 2.43 | **5.67** | 7.51 |
| Second run, `local_factor_past` | 7.87 | 5.00 | 6.66 | 1.57 | 10.60 | 2.44 | 5.69 | 7.53 |
| Second run, `local_factor_both_all` | 7.86 | 4.90 | 6.04 | 1.61 | 10.31 | 2.43 | 5.53 | 7.28 |

**Rule: passed** (5.67 ≤ 8.49, methanol 7.87 ≤ 10.00). 5.67 replaces 5.59 as the headline.

- **The re-scoring reproduces the authors' setting.** Without a measurement model the N2 and H2 errors are 8.74 and
  6.69; the published models have 8.65–8.75 and 6.33–6.45. Nitrogen does not react, so that error is the same for
  any reactor model, and landing on it shows the samples and the error are theirs.
- **Without its measurement model this system is level with the published ones**: 8.62 against 8.49 and 9.06.
  The whole margin (8.62 → 5.67) is the GC factors fitted on the training experiments.
- **Two earlier statements change.** "Water is worse than published" (12.76 against 10.20) was a product of this
  project's mask and plain error: scored the authors' way water is 10.48, level with 10.20 and 11.00. And CO2 is
  level too (6.66 against 6.68 and 6.79), not better.
- Per experiment (six-species total): 025 3.8, 027 7.8, 033 2.0, 041 6.5, 042 3.2, 044 3.1, 053 3.9, 054 5.7,
  076 12.3, 079 8.7. The worst is 076 (CO at 30 %, water at 20 %), then 079 (water at 25 %).

**Closed.** Split, samples and error are now the authors'. What still differs is on this system's side and against
it or neutral: 28 training experiments instead of 34, and its own activity inputs.

### Phase 4j — outcome: TabPFN as the corrector (run by the owner in Colab on a GPU, 14 Nov 2026)

tabpfn package 10.0.0, weights `tabpfn-v3.5-20260909`, default settings. Numbers copied from the owner's output;
they cannot be reproduced here (the weights are gated). Control rows in that run: `baseline` 6.01 / 3.25 / 6.57 /
10.75, `boosting_guard` 5.72 / 1.89 / 4.04 / 8.43.

| Species | `boosting_guard` | `boosting_capped_guard` | `tabpfn_guard` | TabPFN against boosting | Experiments within 10 % (water 15 %) | Rule |
|---|---:|---:|---:|---:|---|---|
| CH3OH | 5.72 | 5.69 | 5.69 | −0.5 % (−5.3 % against the baseline 6.01) | 42 → 39 | fails |
| CO | 1.89 | 1.86 | 2.01 | +6.4 % | 49 → 48 | fails |
| CO2 | 4.04 | 3.86 | 3.33 | −17.6 % | 45 → 46 | **passes** |
| H2O | 8.43 | 8.24 | 7.99 | −5.2 % | 47 → 47 | fails |

- **TabPFN replaces boosting for CO2 only.** There its median error is 1.67 against 3.02. It is slightly worse for
  CO, gains 5 % for water (10 % required) and, like boosting, does not move methanol; for methanol it also loses
  three experiments from the within-10 % count.
- Four-species total with methanol at its baseline and the guarded corrector on the other three: 5.09 with boosting
  everywhere, 4.92 with TabPFN for CO2 (computed from the rows above: (6.01 + 1.89 + 4.04 + 8.43) / 4 and
  (6.01 + 1.89 + 3.33 + 8.43) / 4).
- Same trust level as phases 4h and 4i: development folds used many times, no unused test set.
- The TabPFN weights are under a non-commercial licence. The repository keeps boosting as the default corrector, so
  that everything in it runs without them; the TabPFN row is reported as a result.
- Still to come from the same notebook: the TabPFN row of phase 1 (rate model of the activity sensor).

### Phase 1, the row that was missing: TabPFN as the rate model of the activity sensor (owner's Colab run, 14 Nov 2026)

Same test and rule as phase 1 (mean error at least 10 % below the power law in both tests: ≤ 5.11 and ≤ 6.76).

| Model | Left-out experiment: median / mean / worst | Within 10 % | Unseen charge: median / mean / worst | Within 10 % | Rule |
|---|---:|---:|---:|---:|---|
| Power law | 3.43 / 5.67 / 19.87 | 22 of 27 | 5.75 / 7.51 / 22.01 | 19 of 25 | — |
| TabPFN (v3.5, default) | 4.58 / 7.40 / 22.75 | 19 of 27 | 19.38 / 31.68 / 152.16 | 6 of 25 | **fails** |

Worse than the power law inside the charges it has seen, and four times worse on a charge it has not (mean 31.7
against 7.5). The same pattern as the other learned rate models of phase 1: without the physical form the model does
not carry over to a new charge.

**All idea families of the programme have now been measured.** The foundation model earns one place, as the CO2
corrector of the guarded layer (phase 4j); as a rate model it fails.

## Phase 5 — three claims the system makes that have not been tested: plan fixed before any run (14 Nov 2026)

All idea families have been measured. What is left is not another model; it is three places where the write-up says
or implies something that no run has checked.

**5a — a catalyst charge never seen.** The activity sensor was tested on an unseen charge (phase 0: 5.7 %). The
dynamic four-species system and its correction layer were not: every fold so far had all charges in training.
- Run: train on all charges but one, predict every experiment of the charge left out. Charges 5 (15 experiments)
  and 6 (40) carry the verdict; charge 12 has 2 experiments and is reported only.
- `no_calibration`: the per-charge parameters of the new charge (kinetic offset, CO and CO2 response factors,
  apparent equilibrium constant of the shift) are the averages of the training charges.
- `one_run_calibration`: those four numbers are set from the first control run of the new charge alone; its
  samples are then excluded from the score.
- `one_run_calibration + layer`: the guarded boosting of phase 4i, trained on the other charges.
- **Rule.** "Carries over to a new charge after one control run" is said for a species only if its error on the
  unseen charge is at most 1.5 times its five-fold error on the same charge (phase 4e), for both large charges.
  The layer is called safe on a new charge for a species only if it does not raise that species' error on either
  large charge; otherwise the write-up says it is for charges already seen.

**5b — is the calendar offset of water the instrument or the catalyst?** Phase 4g could not tell. The element
balances can: in a settled period the water leaving the reactor is fixed by the oxygen balance and, separately, by
the hydrogen balance, without using the GC water channel. If the water computed from the balances shows the same
calendar steps as the model's water error, the catalyst changed; if the GC water moves against the balances, the
water channel of the GC moved. Diagnosis, no rule; the verdict is whichever the numbers show, or "cannot be told".

**5c — the 90 % range of water covers 84 %.** A range that does not cover what it says is a defect. Candidates:
the range built per experiment-equal weights is replaced by (i) one built on the per-experiment worst-case
quantile and (ii) one that is wider outside the distance guard. **Rule:** kept only if water coverage is between
88 and 92 % on the development folds; the width is reported, whatever it costs.

Not planned, and why: an "operating-point advisor" built on the model. It would recommend conditions nobody ran,
and nothing in this dataset can check such a recommendation.

### Phase 5a — outcome: a catalyst charge never seen

**Correction recorded.** The first implementation calibrated on the whole first control run, start-up of the fresh
catalyst included (59 to 113 samples). The activity itself is read from the settled last 15 minutes of a control run,
and the calibration should use the same window. Re-run with that window (9 or 10 samples). First-implementation
totals with calibration, kept in `phase5a_scores_first_implementation.csv`: 23.1 (charge 5), 10.0 (charge 6),
4.5 (charge 12). The verdicts below are the same under both implementations.

| Charge left out | Row | CH3OH | CO | CO2 | H2O | Total |
|---|---|---:|---:|---:|---:|---:|
| 5 (15 experiments) | five folds, charge seen | 7.59 | 2.38 | 3.52 | 13.43 | 6.73 |
| | `no_calibration` | 9.66 | 4.81 | 8.29 | 15.74 | 9.63 |
| | `one_run_calibration` | 8.92 | 2.52 | 32.32 | 28.34 | 18.02 |
| | `+ layer` | 17.55 | 9.48 | 24.54 | 13.41 | 16.25 |
| 6 (40 experiments) | five folds, charge seen | 5.05 | 3.79 | 8.54 | 9.74 | 6.78 |
| | `no_calibration` | 8.18 | 5.48 | 8.48 | 14.92 | 9.27 |
| | `one_run_calibration` | 8.44 | 4.20 | 10.22 | 15.40 | 9.57 |
| | `+ layer` | 7.22 | 3.25 | 11.48 | 25.26 | 11.80 |
| 12 (2 experiments, reported only) | five folds, charge seen | 5.81 | 1.81 | 1.79 | 10.38 | 4.95 |
| | `no_calibration` | 10.97 | 5.57 | 10.39 | 10.54 | 9.37 |
| | `one_run_calibration` | 6.47 | 1.60 | 1.82 | 7.26 | 4.29 |
| | `+ layer` | 6.86 | 1.72 | 3.32 | 7.92 | 4.95 |

**Rule (unseen ≤ 1.5 × seen on both large charges): only CO passes** (1.06 and 1.11). Methanol: 1.18 and 1.67.
CO2: 9.2 and 1.20. Water: 2.1 and 1.58.

- **The four-species system does not carry over to a new charge at the accuracy it has on charges it has seen.**
  Without any calibration the total is 9.3 to 9.6 against 6.7 to 6.8.
- **One control run helps methanol and CO and can ruin CO2 and water.** On charge 5 the first control run is the
  first hours of a fresh catalyst; in it the measured CO2 is 37 % below the simulated one and the apparent shift
  equilibrium is 1.6 against 2.8 on the other charges. Carried to the rest of the charge, those two numbers give
  CO2 32 % and water 28 %. On charges 6 and 12 the same calibration is harmless or helps.
- **The correction layer is for charges already seen.** On a new charge it raises the error of at least one species
  on each large charge (methanol 8.9 → 17.6 on charge 5, water 15.4 → 25.3 on charge 6).
- The phase 0 statement stands and is narrower than it may read: the *activity sensor* (methanol, steady periods)
  carries over with one control run (5.7 %). The dynamic model of all four species does not.

### Phase 5b — outcome: instrument or catalyst? Not settled; the evidence leans to the instrument

- **The element balances cannot see water.** In the settled periods of charge 6 the oxygen balance misses by a
  median of 1.9 times the whole water flow and the hydrogen balance by 107 times. Water is a small difference of
  large numbers.
- **The reading of the inert gas moves with the same calendar blocks.** Nitrogen read over nitrogen expected:
  1.083 (to August), 1.102 (September–October), 1.115 (from 19 November), with standard deviations of 0.033, 0.010
  and 0.007. Nitrogen does not react, so that is the measurement chain. Between August and September the carbon and
  oxygen balances also step (0.993 → 0.970 and 0.998 → 0.963).
- **But the sizes do not match.** The nitrogen reading moves by 1 to 2 %; the water offset by 7 to 15 %. Between
  October and November the carbon and oxygen balances do not move at all while the water offset does.
- Verdict: the measurement chain did change at those dates; whether that explains the whole water offset cannot be
  told from these files. A water calibration record of the GC would settle it.

### Phase 5c — outcome: a water range that covers what it says

| System | Range | Covers | Covers, mean per experiment | Half-width | Rule (88–92 %) |
|---|---|---:|---:|---:|---|
| Benchmarked | as before | 84.4 % | 90.5 % | ±17.3 % | fails |
| | per-experiment quantile | 94.0 % | 94.7 % | ±22.9 % | fails (too wide) |
| | **wider outside the guard** | **91.2 %** | 91.4 % | ±18.7 % | **passes** |
| With the layer | as before | 83.6 % | 89.8 % | ±12.8 % | fails |
| | per-experiment quantile | 96.2 % | 95.4 % | ±18.5 % | fails (too wide) |
| | **wider outside the guard** | **91.6 %** | 90.4 % | ±14.5 % | **passes** |

The old range was right for the typical experiment (90.5 % per experiment) and wrong in the pooled count because one
long experiment outside the guard sits beyond it. The kept range uses the usual width inside the guard and the
per-experiment worst-case width outside it. Cost: ±17.3 → ±18.7 % (benchmarked), ±12.8 → ±14.5 % (with the layer).

## Phase 6 — would the model have learned faster if it had chosen the order of the experiments? Plan fixed before any run (15 Nov 2026)

**Why.** Self-driving laboratories let a model choose the next experiment; the authors of this dataset designed some
of their experiments with a model as well (their test table: 10.00 for the hybrid model before the designed
experiments, 8.49 after refitting with them, 11.30 when refitted without them — the labels INIT, OED and NOED are
theirs). This phase asks the same question of this system, on experiments that already exist. It is a replay, not
a new experiment: the model can only choose among the experiments that were actually run.

**Set.** The development experiments of the two large charges (the ten published test experiments stay out; the two
experiments of charge 12 are left out because a fold could then hold a charge the training set has never seen).
Five folds as before. In each fold the test experiments are fixed; the rest is the pool.

**Replay.** Start from the first four experiments of each charge in calendar order. Then add three experiments at a
time, chosen by a strategy that sees only what is known before an experiment is run — its planned operating
conditions — never its measured outlet. After each addition the final system (phase 4f, no correction layer) is
refitted from scratch and scored on the test experiments (four-species total).

**Strategies.**
- `calendar`: the order in which the experiments were really run.
- `random`: three random orders.
- `space_filling`: the experiment farthest, in operating conditions, from those already used. No model.
- `d_optimal`: the experiment that adds most information about the model's parameters (determinant of the
  information matrix, from the sensitivities of the simulated outlet to the eleven shared parameters). This is the
  model choosing.
- `oracle`: the experiment the current model predicts worst. It uses the measured outlet, so it is not a usable
  strategy; it shows how much any ordering could gain.

**Number compared.** The mean of the test error over the acquisition steps (the area under the learning curve),
averaged over the five folds; and the number of experiments needed to come within 10 % of the error reached with
the whole pool.

**Rule.** "The model learns faster when it chooses" is said only if `d_optimal` has a lower mean learning-curve
error than `calendar`, than every one of the three random orders, **and** than `space_filling`. If it beats calendar
and random but not `space_filling`, the statement is "spreading the experiments out is enough; the model's own
choice adds nothing". If nothing beats random, that is the result.

### Phase 6 — outcome (47 development experiments of charges 5 and 6, five folds, 385 refits)

Check: every strategy starts from the same eight experiments (8.04) and ends with the whole pool (6.64).

| Strategy | Mean test error over the learning curve | At 11 experiments | At 14 | Experiments needed to get below 6.70 |
|---|---:|---:|---:|---:|
| `d_optimal` (the model chooses) | **6.69** | 6.81 | 6.57 | 14 |
| `space_filling` (spread out, no model) | 6.71 | 6.84 | 6.53 | 14 |
| `oracle` (sees the answer) | 6.79 | 7.17 | 6.66 | 14 |
| `random`, three orders | 6.85, 6.85, 6.92 | 7.07–7.22 | 6.77–6.96 | 26 for one, 35 or more for the others |
| `calendar` (what was really done) | 6.92 | 7.39 | 7.11 | 23 |

**Rule, by the letter: passed.** `d_optimal` is below the calendar order, below every random order and below
`space_filling`.

**Read fold by fold, the last clause does not hold up.**
- Against the random orders: lower in 5 of 5 folds (mean −0.18).
- Against the calendar order: lower in 4 of 5 folds (mean −0.23; in one fold it is higher by 0.18).
- Against `space_filling`: −0.01, lower in 3 of 5 folds. That is a tie. The rule was written without a margin and
  that was a mistake; the honest statement is the second branch of the rule: **the order matters, and spreading the
  experiments out over the operating conditions gets all of the gain; the model's own choice adds nothing to it.**

**What the gain is.** The accuracy the real order reached after 23 experiments is reached after 14 when the
experiments are chosen for coverage: nine experiments fewer out of a pool of thirty. In error terms the difference
is largest early (6.8 against 7.4 at 11 experiments) and is gone once the pool is used up.

**Three things worth keeping.**
- The first experiments `d_optimal` asks for are MeOH_083, 077, 073, 072 and 082 in every fold, with 034, 036 and
  038. The first five are experiments the dataset's authors designed with their own model-based method. Two
  different models, asked independently which experiments are most informative, point at the same ones.
- The oracle is not the best strategy. Chasing the experiments the model predicts worst brings in the odd ones
  first, and they teach the model less than a well-spread set does.
- From about 14 to 26 experiments the chosen orders are slightly *below* the error with the whole pool (6.46–6.57
  against 6.64). The difference is small and is not claimed as an effect.

**Limits.** A replay can only choose among experiments that were run; it cannot ask for a condition nobody tried.
The starting eight experiments are fixed. One real order, three random orders, five folds. The calendar order is
itself not naive: it is a research programme, with the designed experiments at its end.

## Phase 6b — a new catalyst charge: do well-chosen experiments shorten the way back? Plan fixed before the run (15 Nov 2026)

**Question from the owner:** when the catalyst is replaced by a new charge of the same kind, does the simple rule
of phase 6 still apply? Phase 5a showed that the model does not carry over to a new charge on its own (9.3–9.6
against 6.7) and that calibrating on a single control run is risky. This phase joins the two: the model knows one
charge completely and is given experiments from the new charge a few at a time.

**Set.** The 47 development experiments of charges 5 and 6. Each charge in turn is "the new one"; the other is known
in full. The new charge's experiments are split in three folds by calendar order: one fold is the test, the other
two are the pool.

**Replay.** Start with no experiment of the new charge (its per-charge numbers are those of the known charge).
Add two experiments of the new charge at a time, up to ten, refit the final system from scratch each time, score on
the new charge's test experiments (four-species total).

**Orders.** `calendar` (the first experiments of the new charge, which is what a plant gets by simply waiting);
three `random` orders; `space_filling` (the experiment farthest in operating conditions from everything already in
the training set — the simple rule).

**Rule.** "The simple rule also shortens the way back on a new charge" is said only if `space_filling` has a lower
mean error over the curve than `calendar` and than each random order, on both charges. A margin this time: a
difference below 0.1 point is called a tie. Reported in any case: how many experiments of the new charge are needed
to come within 10 % of the error reached with its whole pool.

### Phase 6b — outcome (180 refits)

Test error on the new charge (four-species total, mean of three folds) against the number of its experiments given
to the model:

| New charge | Order | 0 | 2 | 4 | 6 | 8 | 10 | Mean over the curve | Experiments to come within 10 % of the whole pool |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 6 (35 experiments, pool of 23–24; whole pool 6.48) | `space_filling` | 15.53 | 7.47 | 6.75 | 6.63 | 6.59 | 6.53 | **6.79** | 4 |
| | `calendar` | 15.53 | 7.51 | 7.27 | 7.16 | 7.03 | 6.90 | 7.17 | 8 |
| | `random` ×3 | 15.53 | 7.93–9.00 | 7.38–7.91 | 7.14–7.63 | 6.86–7.27 | 6.83–7.03 | 7.40–7.64 | 8 to 10 |
| 5 (12 experiments, pool of 8; whole pool 6.88) | `space_filling` | 10.45 | 8.27 | 7.65 | 7.09 | 6.88 | | 7.47 | 6 |
| | `calendar` | 10.45 | 8.65 | 7.19 | 6.98 | 6.88 | | 7.42 | 4 |
| | `random` ×3 | 10.45 | 7.20–8.09 | 6.91–7.67 | 6.68–7.13 | 6.88 | | 6.92–7.33 | 2 to 6 |

**Rule (lower than the calendar order and every random order by more than 0.1, on both charges): not passed.**
It holds on charge 6 (6.79 against 7.17 and 7.40–7.64; within 10 % of the whole pool after 4 experiments instead
of 8) and not on charge 5, where the simple rule is no better than the others (7.47 against 7.42 and 6.92–7.33).
On charge 5 there are eight experiments to choose from and the curve ends when they are used up; there is little
room for any order to differ.

**What holds on both charges, whatever the order:** the first two experiments of the new charge do most of the
work (15.5 → 7.5–9.0 on charge 6; 10.5 → 7.2–8.7 on charge 5), and after four to eight experiments the system is
within 10 % of what it reaches with every experiment of that charge.

**Reading for a new charge of the same catalyst.** The rule needs nothing from the catalyst — it looks only at
operating conditions — so it can always be applied. Whether it saves experiments on a new charge is shown on one
charge and not on the other; that is not enough to say it does. What can be said is that a new charge needs its own
experiments, a handful of them, and that one control run is not that handful (phase 5a).
The zero-experiment numbers here are not those of phase 5a: there the model had been trained on the other two
charges with all 57 experiments, here on one charge of the development set.

## Phase 7 — proof of concept on a simulated FCC unit: step 0, what public data exists (15 Nov 2026)

Proposed by the owner. Before any plan, the data was looked at.
- **Public simulated FCC dataset** (github.com/ml-pse/fluid-catalytic-cracking-unit-dataset-for-process-monitoring-evaluation,
  MIT licence): seven CSV files, 46 signals without column names, 1,439 to 10,079 rows each; two files of normal
  operation and five faults (pressure-drop increase, valve leak, flow-sensor drift, condenser efficiency, heat-exchanger
  fouling). **No catalyst activity and no catalyst fault.** It can serve the instrument-drift idea only.
- **Its simulator** (github.com/Baldea-Group/FCC-Fractionator): twelve MATLAB files; no variable for catalyst
  activity or deactivation in the code; MATLAB is not available here.
- Consequence: a proof of concept about the catalyst needs a simulation written for it, with the catalyst activity
  as a hidden state. That is a new piece of work, to be planned with its own rules before any code.

## Phase 7 — from one dataset to a reference: gaps and what fills them (plan, 15 Nov 2026)

The owner's aim: something any engineer with plant or research data can use, an independent reference. One dataset
and one reactor cannot be that. Gaps of this project, each with what was found to fill it:

| Gap (from this project's own results) | Filled by | Kind | Status |
|---|---|---|---|
| No ground truth: instrument or catalyst? (5b) | Synthetic fixed-bed benchmark of Bogojeski et al. (Comput. Chem. Eng. 144, 2021): hidden activity, regeneration cycles; equations and parameters published | independent simulation | equations read; to regenerate |
| Same | FCC simulation written for this project (hidden activity, catalyst make-up, injected sensor bias) | own simulation | approved, not started |
| Gradientless laboratory reactor only | The same fixed-bed benchmark (plug flow) | independent simulation | as above |
| Three charges only for "new catalyst" (5a, 6b) | Rh/TiO2 round robin: one catalyst, four laboratories, 41 runs (audited at the start of this project) | real, public | audited, not modelled |
| Same, method | Shared parameters with partial pooling across charges or units (hierarchical model) | method | not tried |
| Time-series foundation models not measured (only the tabular one) | Chronos-2 / TimesFM as the short-horizon forecaster against the last-gap rule | method | needs downloaded weights |
| Months to years of real plant operation | Nothing public found | — | stays open; only a user's own data fills it |
| Nobody else can run it on their data | A template: data checklist, one notebook that takes a user's table, a report card with the same rules | product | not started |

Published numbers copied for the first benchmark (their Table 3, conversion, test MSE on 215 held-out cycles of a
50-year synthetic record with 2,153 cycles): linear ridge 2.307, kernel ridge 1.635, feed-forward network 1.496,
echo-state network 0.259, LSTM 0.086. Their real plant record (seven years, three catalyst batches, third batch
held out) is not stated to be public; there the best test R² is 0.593.

Order: independent fixed-bed benchmark → FCC simulation → round robin → hierarchical model → time-series foundation
model → template. Each gets its rule before its run.

## Phase 7, cut down on the owner's instruction (15 Nov 2026)

The owner: not a reference in the literal sense; a project a follower can understand, see as complete, and reuse on
real data or a research idea — without letting it branch. Of the six items listed above, **two are kept**:

1. **A template anyone can run on their own table** (`sensor_template.py`, one notebook). It is the activity
   sensor of phase 0 with the tests of phases 0, 4h and 5 around it, written for any reactor: the user names the
   columns. This is the item that serves the aim directly.
2. **A known-truth check, as the template's own test data** (`make_twin.py`): a synthetic record in which the true
   activity is known, moves inside a campaign, and the generating law has a term the template's model does not
   have. It answers the one question real data cannot: does the sensor follow the true activity, or only the
   reference it was trained on?

**Dropped, with the reason:** the FCC simulation (a second simulator written by us adds size, not evidence, once
the twin exists); regenerating the published fixed-bed benchmark (the paper's text does not give the stoichiometry
and molar masses, so it would be regenerated with assumptions — its published numbers stay as cited context); the
four-laboratory data (needs its own reactor model); the hierarchical model (three charges are too few to show it);
time-series foundation models (recent evidence is mixed and the tabular one has been measured).

**The template's fixed rules** (printed with every report):
- R1 — the sensor is worth having only if its mean error is below that of holding the last reference value.
- R2 — the machine-learning variants are kept only if their mean error is at least 10 % below the physical form's,
  and not worse on a unit never seen.
- R3 — the 90 % range must cover 90 % within what the number of campaigns allows (two standard errors).
- R4 — "carries to a new unit after one reference measurement" only if the error there is at most 1.5 times the
  error on units already seen.
- Warnings, not rules: fewer than 15 campaigns; a single unit; a condition that hardly moves.

**Checks before it is handed over.** (a) On this project's own steady periods the template must reproduce the
phase 0 physics sensor (27 experiments). (b) On the twin: "the sensor follows the true activity" is said only if,
on periods after the first of a campaign, its mean error against the **true** activity is below the error of the
held reference against the true activity.

### Phase 7 — outcome: the template and its two checks

**(a) On this project's own steady periods the template gives back phase 0.** 105 periods, 53 campaigns, 3 units;
27 scored experiments. With the symmetric error phase 0 used: median 3.43, mean 5.67 — the phase 0 physics sensor
(3.4 / 5.7). With the plain percentage error the template prints: physics 3.32 / 5.53, hybrid 3.22 / 5.17,
boosting 5.54 / 8.13; holding the previous reference 7.25 / 14.36. Its verdicts on these data: R1 yes (4.8 against
14.4 on the 24 campaigns that have a previous reference), R2 no, R3 yes (25 of 27 covered), R4 yes (7.8 against 5.5).

**(b) On the twin, three random records** (72 campaigns, about 400 periods each):

| Seed | Sensor against the TRUE activity | The campaign's reference against the TRUE activity | Sensor against the reference | Holding the previous reference, against the reference |
|---|---:|---:|---:|---:|
| 0 | 2.30 | 5.31 | 5.05 | 6.64 |
| 1 | 2.51 | 6.67 | 5.90 | 5.83 |
| 2 | 2.36 | 6.25 | 6.04 | 6.02 |

- **Check (b) passed in all three: the sensor follows the true activity** (2.3–2.5 %), better than the reference
  it was trained on (5.3–6.7 %), although the generating law has a term the model does not contain.
- **What the twin shows about real data.** Measured against the reference — the only thing a real plant has — the
  same sensor looks like 5–6 %, and R1 says "no better than holding the last value" in two records of three. Most
  of that apparent error is the reference being hours old and noisy, not the sensor. So on real data the error
  against the reference is an upper bound on the sensor's error, and R1 is a conservative rule: a narrow "no" does
  not show the sensor is useless. How much of this applies to the methanol data depends on how much its activity
  really moves inside an experiment (9 % between two control runs, phase 7 diagnosis); the twin was built with 4 %
  per period, which is a choice, not a measurement.
- R2 no in all three (the hybrid is level with the physical form, boosting alone is worse); R3 yes (90–92 %);
  R4 yes (6.1–8.7 against 5.1–6.0).

**Scope of the template.** Steady periods only; one positive performance number per period; a reference activity
for at least some campaigns. It does not contain the dynamic model, the four-species model or the correction
layer: those are specific to this reactor.
