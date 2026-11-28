# Project 5 — How active is the catalyst right now?

<p align="center">
  <b>A soft sensor for catalyst activity in methanol synthesis: read it from the running data, without stopping for a control run.</b><br>
  Public data only — 64 real experiments on a Cu/ZnO/Al₂O₃ catalyst in a gradientless reactor, 398 logged hours.
</p>

<table>
  <tr>
    <td align="center" width="25%"><h2>6.7 %</h2>error over CH3OH, CO, CO2 and H2O, simulated from the inlet log alone<br><sub>57 held-out experiments</sub></td>
    <td align="center" width="25%"><h2>3.0 %</h2>the same, forecast 30 minutes ahead with the model correcting itself</td>
    <td align="center" width="25%"><h2>5.7 % vs 8.5 %</h2>this system against the best published model, on the published split, samples and metric<br><sub>8.6 without its measurement model</sub></td>
    <td align="center" width="25%"><h2>28 % → 3.4 %</h2>error when the last control run is four experiments old: held, then with the sensor</td>
  </tr>
</table>

> [!NOTE]
> This is a laboratory reactor, not a plant. The method answers the question a plant asks; the numbers describe
> this data set. Nothing here is operating advice for a particular unit.

---

## Use it on your own data

`sensor_template.py` is the part of this project that does not depend on methanol or on this reactor: an activity
sensor with its tests, for any table with one row per steady period. You name the columns (performance, reference
activity, campaign, conditions); it fits the physical form and two machine-learning variants, scores them on
campaigns and units they never saw, builds 90 % ranges, checks the envelope, and prints four verdicts by fixed rules.
`use_on_your_data.ipynb` walks through it three times: on a synthetic record with a known truth, on this project's
data (it gives back the numbers of the first sensor: 3.4 % median, 5.7 % mean), and on your file.

On the synthetic record the sensor is within 2.3–2.5 % of the **true** activity while the reference measurement it
was trained on is 5.3–6.7 % away from it — and scored against that reference, as real data forces one to do, the same
sensor looks like 5–6 %. The error against a reference is an upper bound on the sensor's error.

## The question

A methanol catalyst loses activity, and the loss decides how the reactor is run and when the charge is replaced. The usual
way to know the activity is a **control run**: go back to a fixed reference condition, wait for steady state, measure, and
compare with the first day. In this data set that happened 69 times, about an hour and a half each (median 94 minutes).

Can the activity be read from whatever the reactor is doing at the time, without the control run?

## The path

| Step | Script | What it does | What came out |
|---|---|---|---|
| 1 | `clean_methanol.py` | Reads the 128 raw files; flags, never deletes | 1,493,280 inlet rows, 15,801 GC rows; 2 empty lines removed |
| 2 | `segment_steady.py` | Finds constant-input periods and closes the element balances | 160 periods, 124 settled |
| 3 | `activity_timeline.py` | Activity at the reference point, checked against the published table | 69 control runs; 51 of 62 published values within 2 % |
| 4 | `build_dataset.py` | One row per period: rate, the gas the catalyst sees, activity label | 105 periods in the modelling set |
| 5 | `soft_sensor.py` | Four models and three baselines under one declared test | the tables below |
| 6 | `tracking.py` | What the sensor is worth when control runs are rare | the staleness table |
| 7 | `make_figures.py` | Figures from the result tables only | `figures/` |

## What it found

**1. The published activity is reproducible from the raw files.** Methanol flow at the reference point, divided by the same
flow in the first control run of the charge: 51 of 62 published values within 2 %, 58 within 5 %, median difference 0.35 %.
The four that do not match each have a reason in the files (no reference period in the file; 20 minutes logged after a
7-hour pause; a value measured after a hydrogen treatment; a value measured before the deposited file starts).

**2. Activity is not a smooth curve in time.** Between consecutive experiments it fell by more than 2 % in 34 of 54 cases
and *rose* by more than 2 % in 11, the largest rise +28 % in less than a day. Inside single experiments with two control
runs it changed between −21 % and +22 % within hours. What the catalyst was fed matters, not only how long it ran.

![Activity over time on stream](figures/fig1_activity_timeline.png)

**3. The sensor reads the activity to about 3 %.** In a gradientless reactor the rate is measured directly and the outlet
gas is the gas the catalyst sees, so every steady period gives `rate = activity × f(T, partial pressures)`. With a model of
`f`, the activity follows from any steady period. On 27 experiments held out one at a time, scored only on periods that are
*not* control runs:

| Method | Median error | Mean error | Within 10 % | Worst |
|---|---:|---:|---:|---:|
| **Hybrid** — rate law + gradient boosting on its residual | **2.9 %** | **5.2 %** | 23 of 27 | 23 % |
| **Physics** — Arrhenius × power law × distance from equilibrium | 3.4 % | 5.7 % | 22 of 27 | 20 % |
| ML on the gas in the reactor | 4.1 % | 9.7 % | 19 of 27 | 40 % |
| ML on the feed settings | 7.5 % | 14.2 % | 16 of 27 | 45 % |
| *Baseline:* deactivation law in time, fitted on the other experiments | 4.8 % | 12.4 % | 20 of 27 | 83 % |
| *Baseline:* the previous experiment's control run | 6.4 % | 18.9 % | 17 of 26 | 188 % |
| *Baseline:* mean activity of the other experiments | 34.9 % | 52.9 % | 2 of 27 | 185 % |

The time law looks close on the median, but it is fitted on control runs before *and after* each experiment, which no
operator has, and its misses are large. The sensor's gain is in the tail.

![Sensor against the control run](figures/fig2_sensor_vs_control_run.png)

**4. Physics transfers to a new catalyst charge; machine learning alone does not.** Train on the other charges, give the new
charge one calibration run (the one that defines activity = 1 anyway), then no control run at all:

| Method | Median error | Mean error | Within 10 % | Worst |
|---|---:|---:|---:|---:|
| **Physics** | **5.7 %** | **7.5 %** | 19 of 25 | 22 % |
| Hybrid | 7.0 % | 8.7 % | 16 of 25 | 27 % |
| ML on the gas in the reactor | 17.8 % | 37.8 % | 5 of 25 | 209 % |
| ML on the feed settings | 32.2 % | 43.5 % | 3 of 25 | 194 % |
| *Baseline:* deactivation law learned on the other charges | 36.2 % | 32.6 % | 2 of 25 | 67 % |

The boosted residual helps a little inside a known charge and hurts on a new one. The plain rate law is the model to carry
to a new charge: activation energy 97 kJ/mol, orders 0.18 in CO, −0.01 in CO₂ and 0.71 in H₂.

![Methods compared](figures/fig3_methods.png)

**5. A control run goes stale fast; the sensor does not.** Same 25 experiments, same hard setting (kinetics from the other
charges, one calibration run). The activity is taken from the control run made 1, 2, 4 or 8 experiments earlier:

| Age of the last control run | Held as it is | Held + sensor |
|---|---:|---:|
| 1 experiment | 5.9 % | 5.4 % |
| 2 experiments | 14.7 % | 5.3 % |
| 4 experiments | 28.5 % | 3.4 % |
| 8 experiments | 54.5 % | 5.2 % |

The sensor alone, with no control run after the first, is at 5.7 % (mean 7.5 %, worst 22 %) — about what a control run
from the previous experiment gives on the median (5.9 %), and better where it matters (mean 12.2 %, worst 57 %).

![Stale control run](figures/fig4_stale_control_run.png)

**6. It says when not to trust it.**
- **90 % range:** from an inner leave-one-out loop that excludes the scored experiment. It covers 24 of 27 experiments,
  with a half-width of about ±19 %.
- **Envelope:** a period far from every training period in (1/T, ln p_CO, ln p_CO₂, ln p_H₂) is flagged. All 10 periods
  with a single carbon source (CO only or CO₂ only) are flagged, and the sensor's error there is 349 % (median). Inside
  the declared set only 2 of 27 experiments fall outside, too few to say more.
- **Not settled:** on periods whose outlet was still drifting, the error of a single period is 9.8 % (median, 12 periods).

**7. Inside a long run.** Applied to every GC sample of one 74-hour experiment the model never saw, the sensor stays within
4.1 % of the line between that experiment's two control runs. It also shows a step of about 4 % when the feed changes back
to the reference feed: that step is the sensor's bias between two feeds, not the catalyst.

![Trace inside a 74-hour run](figures/fig5_trace_74h.png)

## Where the programme ended: the final system

One model, driven by the inlet log only, with the activity of an experiment taken from its first control run:
a well-mixed reactor, a power law for methanol refitted on whole trajectories, and a reversible shift reaction for
water. Scored on 12,742 GC samples of 57 experiments, each predicted by a model that never saw it (five folds).

| Species | Open loop | Corrected forecast, 30 min ahead | 90 % range covers | Half-width |
|---|---:|---:|---:|---:|
| CH3OH | 6.1 % | 2.9 % | 92.1 % | ±14.6 % |
| CO | 3.2 % | 2.2 % | 89.9 % | ±8.1 % |
| CO2 | 6.3 % | 1.8 % | 92.4 % | ±12.4 % |
| H2O | 11.2 % | 5.4 % | 88.6 % | ±20.1 % |
| **Mean of the four** | **6.7 %** | **3.0 %** | 90.7 % | ±13.8 % |

What each step was worth (methanol / four-species total): no dynamics 20.8 / — → reactor mixing 6.6 / — → kinetics
refitted on trajectories 6.0 / 29.3 → water by a rate law 6.2 / 14.3 → water from the shift equilibrium 6.0 / 10.6 →
**reversible shift reaction 6.1 / 6.7**.

This model also uses one fitted GC response factor per charge for CO and CO2 and one apparent equilibrium constant
per charge for water.

## External benchmark — the split of the paper that published the data

The system above, unchanged, was fitted once on the paper's training experiments and its predictions for the paper's
ten test experiments were frozen. They are scored the way the authors' own code scores a model: the same GC samples
(first 19 of each experiment dropped, two experiments cut where their code cuts them), measured fractions normalised
to sum to one, error = |predicted − measured| / (measured + 0.001), "total" = mean over six species.
Protocol and rule were written before each step (`PROGRAM.md`).

![Published models against this system on the published split](figures/fig7_external_benchmark.png)

| Test MAPE, % | CH3OH | CO | CO2 | H2 | H2O | N2 | Mean of six | Mean of the four reacting |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Published, mechanistic | 12.70 | 8.72 | 6.79 | 6.45 | 11.00 | 8.75 | 9.06 | 9.80 |
| Published, hybrid | 10.00 | 9.05 | 6.68 | 6.33 | 10.20 | 8.65 | 8.49 | 8.98 |
| **This system** | **7.87** | **5.00** | 6.66 | **1.57** | 10.48 | **2.43** | **5.67** | **7.51** |
| This system without its measurement model | 9.59 | 9.58 | 6.97 | 6.69 | 10.17 | 8.74 | 8.62 | 9.07 |

What the table says, in order of importance:
- **The rule passed**: total ≤ 8.49 and methanol ≤ 10.00.
- **Without its measurement model this system is level with the published ones** (8.62, between 8.49 and 9.06), and
  its N2 and H2 errors (8.74, 6.69) land on the published values (8.65–8.75, 6.33–6.45). Those two errors are the GC,
  not the reactor model: nitrogen does not react.
- **The margin is the measurement model.** One factor per charge for the nitrogen reading and one for hydrogen,
  fitted on the training experiments, take N2 from 8.7 to 2.4 and H2 from 6.7 to 1.6, and with them methanol and CO.
- **Water and CO2 are level with the published models**, not better: 10.5 against 10.2 and 11.0; 6.7 against 6.7 and 6.8.
- Before the authors' code was available the same predictions were scored with this project's own sample mask and
  the plain percentage error: 5.59, with water at 12.8. The difference in water comes from the 0.001 in their
  denominator and from the samples they drop.

**A second run, after a phase aimed at water, changed almost nothing.** Phase 4g looked for the water error on
49 development experiments (the ten test experiments removed). Half of it is one constant offset per experiment that
follows the calendar, not the operating conditions. No change to the chemistry passed its rule; a factor taken from
the neighbouring experiments did (water 10.8 → 8.7 on the development folds, 9.1 using earlier experiments only).
On the published split, scored the authors' way, the same factor leaves water at 10.3–10.6 and the total at
5.5–5.7. The published test set has been used twice, in this order, and is not used again.

**A correction layer, not benchmarked.** Gradient boosting on the error of each species, applied only at operating
points close to the training experiments (phases 4h and 4i), on the development folds:

| | Benchmarked system | With the correction layer |
|---|---:|---:|
| CH3OH | 6.0 | 6.0 — the correction fails its rule for methanol and is not used |
| CO | 3.3 | 1.9 |
| CO2 | 6.6 | 4.1 |
| H2O | 10.8 | 7.2 |
| Four-species total | 6.65 | 4.79 |

A tabular foundation model (TabPFN, weights v3.5, default settings) was tried in place of the boosting under a rule
written before the run. It replaces it for CO2 only (4.0 → 3.3, median 3.0 → 1.7); it is slightly worse for CO, gains
5 % for water where 10 % was required, and does not move methanol. Boosting stays the default so that the repository
runs without gated weights.
As the rate model of the activity sensor the same foundation model fails: mean error 7.4 % against 5.7 % for the
power law on left-out experiments, and 31.7 % against 7.5 % on a catalyst charge it has not seen.

With the layer the forecast 30 minutes ahead goes from 2.4 % to 2.0 % (mean of four) and the 90 % ranges narrow
from ±13.4 % to ±10.8 % at the same coverage. The water range covered 84 % instead of 90; a range that is wider at
operating points far from the training experiments covers 91 to 92 % (phase 5c), at ±14.5 % with the layer.

Without the guard the same boosting doubles the methanol error (12.6) and raises the water error (12.4): one long
experiment at an operating point nobody else has is enough. The layer was developed on these folds and there is no
unused test set left to confirm it (`PROGRAM.md`).

Limits of the comparison: one training experiment of the paper (081) is not in the public dataset and five have no
activity value there, so this system trained on 28 experiments where the paper had 34; its activity inputs are its
own readings of the control runs, where the authors use a fixed table (for experiment 041 they interpolate between
its neighbours, this system holds the value of the previous experiment); 28 of the 2,193 samples the authors score
have no saved prediction (22 of them in one experiment) and are left out.

Outside the conditions the training folds saw (1.2 % of the samples) the error is larger for three of the four
species (water 56 % against 11 %).

## Would the model have learned faster if it had chosen the experiments?

A replay on the experiments that exist: start from eight, add three at a time in different orders, refit, score on
held-out experiments (five folds, 385 refits; rule written before the run).

![Test error as experiments are added in different orders](figures/fig8_replay.png)

- **The order matters.** The accuracy the real order reached after 23 experiments is reached after 14 when the
  experiments are chosen to cover the operating conditions.
- **A model is not needed to choose.** Choosing by the information matrix of the model (6.69 averaged over the
  curve) and simply spreading the experiments out (6.71) are tied; both beat the random orders (6.85–6.92) in every
  fold and the real order (6.92) in four folds of five.
- **The model asks first for the experiments the dataset's authors designed** with their own model-based method
  (083, 077, 073, 072, 082), in every fold.
- Chasing the worst-predicted experiments (an oracle that sees the answers) is not the best order.

A replay cannot ask for a condition nobody ran; it only reorders what exists.

**On a new catalyst charge** (the model knows one charge completely and is given experiments of the other, two at a
time): the first two experiments bring the error from 10–16 % down to 7–9 %, and four to eight bring it within 10 %
of what all experiments of that charge give. Choosing them for coverage halves that number on one charge (4 instead
of 8) and makes no difference on the other, where there were only eight to choose from; the rule written before
the run asked for both, so the benefit of choosing is not established for a new charge.

## Phases 1 and 2 — after the first sensor

The programme, its targets and every decision rule are in [`PROGRAM.md`](PROGRAM.md), written before each run.

**Phase 1 — no model family beat the power law.** Langmuir–Hinshelwood (Graaf form), quadratic surface, Gaussian
process, boosted and randomised trees, power law + GP, a three-model ensemble: none lowered the mean error by 10 % in
both tests. A second activity reading from the water rate made things worse (12 % median when averaged in, against
3.4 %). Table: `out/phase1_scores.csv`. A tabular foundation model is still to be run (it needs gated weights).

**Phase 2 — a dynamic model of the whole experiment.** A well-mixed reactor balance driven by the inlet log only, with
the activity of the experiment fixed from its first control run, scored at 12,742 GC samples of 57 experiments in five
folds:

| Model | Methanol trajectory MAPE | Periodic operation: error of the time-averaged methanol flow |
|---|---:|---:|
| No dynamics (steady state at every instant) | 20.8 % | 5.1 % |
| Reactor mixing, kinetics from steady periods | 6.6 % | 4.0 % |
| **Reactor mixing, kinetics refitted on whole trajectories** | **6.0 %** | **2.7 %** |
| Catalyst lag (three forms) | 6.6 % | 4.0 % |
| Two catalyst states | 6.2 % | 3.1 % |
| Slow drift of the activity with the gas | 7.2 % | 2.7 % |
| Neural differential equation | 8.8 % | 2.4 % |

No catalyst-state model passed the rule (10 % better on both numbers). What helped was fitting the kinetics on all
the data, and an effective mixing volume 1.54 times the published gas volume. The published models report a methanol
test MAPE of 10.00 (hybrid) and 12.70 (mechanistic) on the authors' own split, and a periodic prediction 26 % above the
measurement with an assumed activity; those are not the same split or the same activity input, and the authors' split
is run in the external benchmark above.

The dynamic model also reads the activity where the steady sensor cannot: during periodic forcing it is within 3.0 %
of the control run (median, nine experiments, worst 5.9 %). From all samples outside control runs (at least 20
samples, 29 experiments): 3.6 % median, 4.0 % mean, 28 within 10 %.

**What is still wrong:** the first 45 minutes of an experiment (8.3 %) and the experiments whose activity moved by
about 20 % between their own control runs (up to 33 %).

![Dynamic model on three held-out experiments](figures/fig6_dynamic_model.png)

**Phase 3 — the activity while it moves.**
- *Inside an experiment:* carrying the present gap between measurement and simulation forward cuts the error of a
  30-minute forecast of methanol from 5.3 % to 3.0 % (median error 4.2 % → 1.1 %). Smoothing, a trend and gradient
  boosting added nothing to that. The correction is worse than no correction in the experiment that switches
  between a mixed feed and a single carbon source (35 % against 18 %).
- *From one experiment to the next* (54 transitions, charge never seen): holding the last control run is off by 5.8 %
  (median) and 14.2 % (mean). A linear model on idle days, hours run, missing experiments and the dynamic model's
  reading at the end of the previous experiment brings that to 4.5 % and 8.8 %, and the worst case from 188 % to 42 %.
  Fifteen transitions are still off by more than 10 %: what happens to the catalyst between files is not logged.

**Phase 4a — all four species: not there yet.** With CO and CO2 added, the open-loop model is at 6.0 % (CH3OH),
5.2 % (CO) and 6.3 % (CO2). A two-reaction extension for water failed its rule: water is predicted with a median error
of 53 %, although the measured water is a real signal (2.6 to 3.5 times its shift-equilibrium value at the reference
point, and it follows the activity). The published total is therefore not matched.

**Phase 4b — water does not follow the methanol activity.** At the reference point, while the methanol activity went
from 1.00 to 0.14, the water rate stayed between 2.4 and 3.7 mol/h/kg: it scales with the activity to the power 0.06
over all steady periods. Assuming one common activity factor, as the published models do, predicts the steady water
rate with a median error of 39 %; giving water its own exponent brings that to 8 %. In the dynamic model the
four-species total falls from 29.3 to 14.3 (CH3OH 6.2, CO 3.4, CO2 7.3, H2O 40 with a median of 16). The published
total is not matched.

**Phase 4c — refitting water on whole trajectories did not pass.** It helped water in the typical experiment
(within 15 % in 37 of 57, up from 30) but not the pooled total (15.1 against 14.3), and it cost methanol accuracy. One
74-hour experiment at an operating point no other experiment has carries 23 % of the water samples, and the model
predicts twice the measured water there.

**Phase 4d — water is set partly by the shift equilibrium.** Writing the water fraction as a constant times the shift
equilibrium of the simulated gas, with a fitted exponent (0.58) and temperature slope, brings the four-species total to
10.6 (CH3OH 6.0, CO 5.2, CO2 6.3, H2O 25 with a median of 18). The plain equilibrium fixes the long half-flow
experiment (110 % → 9 %) and breaks the CO2-rich feeds, where water is limited by the rate instead. The published
total is still not matched.

**Phase 4e — a reversible shift reaction closes most of the gap.** With `CO2 + H2 ⇌ CO + H2O` inside the reactor
balance, limited by an apparent equilibrium when it is fast and by its rate when it is slow, the open-loop model
predicts all four species from the inlet log: CH3OH 6.1 %, CO 3.2 %, CO2 6.3 %, H2O 11.2 %, total **6.7 %** on
12,742 GC samples of 57 held-out experiments (water within 15 % in 48 of them). The published total over the same four species is 8.98
on the authors' own split (8.49 is their mean over six species); that split is run in the external benchmark.

## How it was tested

Declared in `soft_sensor.py` before the results above were produced:

- **Modelling set:** settled periods, feed with both CO and CO₂, experiments that have a control run — 105 periods from
  53 experiments (57 control runs, 48 others), 219–260 °C, 30–50 bar.
- **Leave one experiment out:** no period of the scored experiment is ever in training.
- **Scored only where it is not trivial:** on periods that are not control runs, against the control-run activity of the
  same experiment. 27 experiments qualify (21 from one charge, 5 from another, 1 from the third).
- **Leave one charge out:** train on the other charges; the new charge gets only its first control run.
- **Fixed settings:** gradient boosting with 300 trees of depth 3 (200 of depth 2 for the residual), learning rate 0.05,
  subsample 0.8. Nothing was tuned on a test fold.
- **Every model has one offset per catalyst charge.**

**Checked independently.** The physics result was recomputed with a separate least-squares implementation: 3.5 % median
and 5.8 % mean against 3.4 % and 5.7 % from the script. Three steady periods were recomputed straight from the raw files
and match the tables exactly. The cleaned measurements equal the raw ones in all 64 experiments.

**Said plainly:** a quick trial was run before this test was declared (boosting on feed settings, no settled filter:
12.1 % median against 32.6 % for the mean). The hybrid was named the headline model beforehand; the physics model turned
out to be the one that transfers.

## Where it stops being reliable

- **A new catalyst charge.** The activity sensor carries over to a charge it has not seen after one control run
  (5.7 %). The dynamic model of all four species does not: trained on the other charges it is at 9.3 to 9.6 % against
  6.7 to 6.8 % on charges it has seen, and calibrating its CO2 and water terms on the first control run of a fresh
  catalyst can make them much worse (CO2 32 %, water 28 % on one charge). Only CO passes the rule. The correction
  layer is for charges already seen; on a new one it raises the error.
- **The water offset between experiments.** It follows the calendar. The reading of the inert gas moves at the same
  dates, which points to the measurement chain, but by 1 to 2 % where water moves by 7 to 15 %; the element balances
  cannot resolve water. Not settled from these files.

- **A gradientless laboratory reactor.** The rate is measured directly here. In a fixed bed the gas changes along the bed,
  and the same idea needs a reactor model in between.
- **Small numbers.** 27 scored experiments; 25 for the unseen-charge test, of which 20 come from one charge.
- **Only steady periods with CO and CO₂ in the feed.** Forced periodic operation (13 experiments, 43.7 hours) and the
  single-carbon feeds are outside what was tested.
- **The label is itself a measurement.** Activity changes by up to ±20 % inside an experiment, so the control run is not an
  exact truth for a period measured hours later.
- **Absolute rates carry a GC bias.** The hydrogen balance closes at 0.86 (median) and the nitrogen reading is about 10 %
  high. Activity is a ratio, so most of this cancels; absolute rates do not.
- **Time on stream cannot be rebuilt from the files.** In 29 of 61 cases the published value advances by an amount that
  differs from the file length by more than an hour. One charge is covered (7.46 logged days against 7.36 published);
  another has 8.63 of 12.09 days, the third 0.43 of 7.37.
- **Between two control runs of one experiment** the sensor had usable periods in only three cases: it followed a 13 % drop
  (it read −14 %), missed a 4 % rise, and was 19 % low on a fresh catalyst.

## Data and sources

- **Experiments:** Kaps, Lothar, Wieland Kortuz, Tanya Stefanova Wolff, and Andreas Seidel-Morgenstern. 2025.
  "Methanol Synthesis in a Berty Reactor with CZA Catalyst." Edmond, V2.
  [https://doi.org/10.17617/3.ANXNFF](https://doi.org/10.17617/3.ANXNFF). Edmond is the open research data repository
  of the Max Planck Society; licence CC BY 4.0. 64 experiments on three catalyst charges, March 2024 to June 2025.

  ```bibtex
  @data{3.ANXNFF_2025,
    author    = {Kaps, Lothar and Kortuz, Wieland and Stefanova Wolff, Tanya and Seidel-Morgenstern, Andreas},
    publisher = {Edmond},
    title     = {{Methanol synthesis in a Berty reactor with CZA catalyst}},
    year      = {2025},
    version   = {V2},
    doi       = {10.17617/3.ANXNFF},
    url       = {https://doi.org/10.17617/3.ANXNFF}
  }
  ```
- **Published models and their code:** Kaps et al., *Computers & Chemical Engineering* 204 (2026) 109387; the split,
  the sample filter and the error definition of the external benchmark are read from the authors' repository,
  `kosinus.math.uni-magdeburg.de/AlCap23/berty-parameter-estimation`.
- **Equilibrium constants:** Graaf, Sijtsema, Stamhuis & Joosten, *Chem. Eng. Sci.* 41 (1986) 2883.
- **Defects found in the data:** `out/defects_log.csv`, 124 entries, each with its count and what was done about it.

## Reproduce

```bash
pip install numpy pandas scipy scikit-learn matplotlib pyarrow
python clean_methanol.py     RAW_DIR out      # RAW_DIR = the unzipped deposit
python segment_steady.py     out
python activity_timeline.py  out
python build_dataset.py      out
python soft_sensor.py        out              # about 6 minutes
python tracking.py           out
python make_figures.py       out figures
python phase1_rate_models.py out              # phase 1, about 1.5 minutes
python phase2_dynamic.py     out              # phase 2, about 10 minutes (8 of them the neural variant)
python phase2_inside.py      out
python phase2_figure.py      out figures
python phase3_tracking.py    out              # phase 3, about 30 seconds
python phase4_species.py     out              # phase 4a, about 20 seconds
python phase4b_water.py      out              # phase 4b, about 35 seconds
python phase4c_refit.py      out              # phase 4c, about 35 seconds
python phase4d_equilibrium.py out             # phase 4d, about 15 seconds
python phase4e_reversible.py out              # phase 4e, about 35 seconds
python final_system.py       out              # the final table, 6 seconds
python external_benchmark.py out              # the published split, 10 seconds
python phase4g_water.py     out              # water candidates on development folds, 90 seconds
python external_benchmark_second.py out       # second and last run on the published split
python external_benchmark_rescore.py out      # the frozen predictions scored the authors' way
python phase4h_guarded.py   out              # exploratory: guarded boosting on the water error, 1 minute
python phase4i_species.py   out              # the same correction for every species, 90 seconds
python final_system_corrected.py out          # final table with and without the correction layer
python phase4j_tabpfn.py    out              # TabPFN as the corrector; needs a Prior Labs key and a GPU
python phase5a_new_charge.py out              # the system on a catalyst charge never seen, 1 minute
python phase5bc_checks.py   out              # balances against the water offset; a water range that covers 90 %
python phase6_replay.py     out              # replay of the experiment order, about 15 minutes, resumable
python phase6_replay.py     out --summary figures
python phase6b_new_charge.py out              # the same replay on a new catalyst charge, 6 minutes
python make_twin.py twin.csv                  # synthetic record with a known true activity
python sensor_template.py TABLE.csv CONFIG.json OUT   # the reusable sensor and its tests, on any table
python benchmark_figure.py   out figures
```

The seventeen notebooks (`phase1_rate_models.ipynb`, `phase2_dynamic.ipynb`, `phase3_tracking.ipynb`, `phase4_species.ipynb`, `phase4b_water.ipynb`, `phase4c_refit.ipynb`, `phase4d_equilibrium.ipynb`, `phase4e_reversible.ipynb`, `final_system.ipynb`, `external_benchmark.ipynb`, `phase4g_water.ipynb`, `phase4h_guarded.ipynb`, `phase4i_species.ipynb`, `phase4j_tabpfn.ipynb`, `phase5_checks.ipynb`, `phase6_replay.ipynb`, `use_on_your_data.ipynb`) run the same code cell by cell in Colab.

`out/inlet_clean.parquet` (144 MB) is not kept in the repository; step 1 rebuilds it in about 10 seconds.
