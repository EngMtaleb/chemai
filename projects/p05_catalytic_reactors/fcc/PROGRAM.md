# Project 9 — FCC Scout: from a laboratory test to a refinery decision

Programme and record. Rules are written before each run; results are added under them.

## 1. Research map (read 2026-11-17; numbers copied from the sources named)

| Work | What it does | Numbers from the source |
|---|---|---|
| Chen, Xie, Xu, Zhang, *Nature Communications* 16 (2025), DOI 10.1038/s41467-025-63982-2; code and data on GitHub (MIT) | Molecular-level kinetic model of naphtha catalytic cracking from laboratory runs → 10 000 simulated cases → network; transfer to a pilot riser with bulk-property equations | Peer-review file: 15 real pilot runs on one naphtha (+1 on another), one catalyst; training data generated inside the range of those 15 points; error on the 15 points 0.3 wt%; laboratory surrogate R² 0.953 against 0.910 (single ResNet) and 0.736 (single network). Reviewers: deactivation not treated, one catalyst and two feeds, uncertainty not treated in full |
| Santander, Kuppuraj, Harrison, Baldea, *Comput. Chem. Eng.* 164 (2022) 107900; Matlab code on GitHub | Open dynamic FCC + fractionator model (McFarlane "Model IV" with an 11-lump riser) for benchmarking control and learning | 12 files, 2 693 lines (counted here) |
| ML-PSE data set on GitHub (MIT) | Simulated with the model above: normal operation (2 days, 7 days) and 5 faults (1 day each), one sample per minute, 46 signals | read here: 7 files, 47 columns (time + 46 signals); the 7-day file has 10 080 rows; in it only the feed flow (161.5–168.8 lb/s), the ambient temperature and the feed temperature vary |
| Acosta-López and de Lasa, *Processes* 12 (2024) 61 | CPFD riser simulations + network for six variables incl. coke | 216 simulations; averaged regression coefficient 0.83 (as quoted on the publisher's summary page) |
| Stratiev et al., *ACS Omega* 2021, DOI 10.1021/acsomega.0c06207 (CC BY-NC-ND) | Laboratory ACE cracking of five feeds on four commercial catalysts, and the same catalysts in a commercial unit | 13 catalyst–feed combinations (kinetic constant, Δcoke, conversion), 7 commercial cases. **Numbers not opened: this is the final blind test** |
| Büchele, TU Wien, Zenodo 10.5281/zenodo.5549824 (CC BY 4.0) | FCC pilot plant, VGO with 0/5/10 % of two bio-oils, riser at 530 and 550 °C | read here: about 10 conditions, 3–5 repeats each |

Checked here on the 15 real pilot points of the first work: the mean of the other 14 points gives
0.57 wt%, a straight line in the three conditions 0.58 wt%; 14 of the 15 points lie within 1 % of
the range from a generated training row.

## 2. What is ours

1. A learner pre-trained on simulated reactors of other reactions (project 8, phase 13), applied
   to a reaction it has not seen.
2. The practical question measured directly: how many tests identify a new feed or a new
   catalyst, with a range on every prediction.
3. Catalyst choice: from a few laboratory tests to the ranking on the commercial unit.
4. Coke and activity read from operating data (on the simulator only; no plant data are public).

## 3. Benchmark and targets

* Training: simulation + the TU Wien pilot file (+ the 15 pilot points, with and without).
* Development check: part of the TU Wien file held aside.
* **Final test, opened once with the frozen system:** the Stratiev laboratory and commercial
  tables. Small (13 + 7 cases): it can show whether catalysts are ranked correctly, not a
  precise accuracy.
* Reference numbers on real data: 0.57 wt% (simplest rule) and 0.3 wt% (published) on the 15
  pilot points, under a stricter protocol than the published one (shown points and hidden points
  kept apart).

## 4. Programme

* Phase 1: Python port of the reactor–regenerator section of the open model, checked against
  the public data set.
* Phase 2: classical baselines and newest ready-made models on simulator tasks (coke sensor,
  new feed, new catalyst).
* Phase 3: our method (kinetic prior + pre-trained learner), few-shot.
* Phase 4: real pilot data (15 points; TU Wien file).
* Phase 5: the blind test.

## 5. Phase 1 — rule (written 2026-11-17 before the port is run)

Scope: reactor, riser kinetics (11 lumps, 50 reactions, catalyst decay), regenerator, blowers,
catalyst circulation and the six controllers of `FCC.m`, `PFR.m`, `zposition.m`, `zcyc.m`. The
fractionator is not ported; its two feedbacks to the reactor section are replaced: wet-gas flow
proportional to the molar flow of C4 and lighter leaving the reactor (factor set at the published
initial state), condenser temperature held at its initial value.
* **F1 (steady state):** at the initial state published with the code, every physical state
  drifts by less than 0.1 % of its value per minute.
* **F2 (same numbers):** at that state, every signal of the first row of the public data that
  can be identified by its value agrees within 0.5 %.
* **F3 (same dynamics):** driven by the feed flow and ambient temperature of the public 7-day
  file, the reactor-section signals follow the public ones: for at least 80 % of the mapped
  signals that vary, correlation at least 0.9 and mean absolute difference at most 1 % of the
  signal's mean.

### Phase 1 — result (2026-11-17)

Files: `fccsim.py` (the port, 37 states, 52 outputs; two routines compiled with numba, 0.15 ms per
evaluation), `phase1.py`, `out/phase1_compare.csv`, `out/phase1_responses.csv`,
`out/fig1_port_against_public_data.png`. The 7-day run takes about 4 minutes on 2 cores.

* **F1 met:** largest drift of a physical state at the published initial state 0.0001 % per minute.
* **F2 met:** 30 signals of the first row identified (columns 5–34 of the file); largest difference
  0.016 %.
* **F3 met:** all 10 080 minutes; 23 of the 30 signals vary; 20 of 23 (87 %) meet both conditions,
  with correlation 0.99–1.00 and mean difference 0.0005–0.005 %. The three that fail are the
  wet-gas signals (valve V4, compressor current, wet-gas flow: differences 3.2, 5.0 and 4.0 %):
  they depend on the fractionator, which is replaced here by a proportional rule. Columns 35–47
  of the file are fractionator signals and are not produced.

Limits to carry forward:
1. The wet-gas side (3 signals) and the fractionator (13 signals) are not reproduced. Product
   yields are taken at the reactor outlet, grouped here by molecular weight.
2. The model has one feed property (API gravity) and no catalyst property. Catalysts enter
   through what is added in `Catalyst` (activity, coke-making, gas-making, decay, or any of the
   50 rate constants). Simulated "catalysts" are therefore teaching material for the learner,
   not a description of commercial catalysts.
3. Coke on regenerated catalyst does not lower the riser activity in this model (the decay term
   depends only on the catalyst residence time).
4. Coke on spent and on regenerated catalyst are states of the model but are not among the 46
   public signals: they are natural targets for the coke sensor of phase 2.

Check of behaviour, settled plant after one change (not part of the rule; wt% of feed):

| Case | Conversion | Gasoline | LPG | Coke | Coke on regenerated catalyst, wt% | Air, lb/s | O2 in flue gas, % |
|---|---|---|---|---|---|---|---|
| base | 75.2 | 42.0 | 26.5 | 3.83 | 0.25 | 77.7 | 0.012 |
| riser 10 °F hotter | 76.4 | 41.6 | 27.5 | 3.98 | 0.20 | 84.4 | 0.154 |
| heavier feed (API 22) | 75.0 | 42.0 | 26.2 | 3.92 | 0.27 | 79.1 | 0.009 |
| catalyst 20 % less active | 72.8 | 41.4 | 25.3 | 3.78 | 0.23 | 77.5 | 0.023 |
| catalyst makes 30 % more coke | 75.5 | 41.5 | 26.2 | 4.88 | 1.17 | 84.4 | 0.000 |
| catalyst decays 1.5 times faster | 71.7 | 41.1 | 24.8 | 3.75 | 0.22 | 77.4 | 0.033 |

The coke-making catalyst uses up the oxygen and coke builds up on the regenerated catalyst
(0.25 → 1.17 wt%): the unit is short of air, as a real unit would be.

## 6. Phase 2 — baselines on the simulator (rule written 2026-11-17 before any run)

Added to the research map for this phase (read 2026-11-17):
* TabPFN-2.5 report, arXiv 2511.08667: built for up to 50 000 rows and 2 000 features; default
  model wins against default XGBoost on 100 % of small to medium classification sets and 85 %
  for regression on the larger sets. The package installed here asks for newer gated weights
  (v3.5); they cannot be downloaded in this workspace, so that model runs in the notebook on
  the user's machine and its numbers are entered from his run.
* PTQ Q2 2026 (catalyst supplier article): laboratory ACE comparison of two equilibrium
  catalysts reported differences of −0.57 wt% bottoms and −0.63 wt% coke. Practical yardstick:
  catalysts differ by about half a wt%, so a prediction that is to rank catalysts must be
  finer than that.
* FCC S.A. technical note, July 2025: the ACE test is a fixed fluidized bed, isothermal, with
  residence time unlike the commercial riser — the known reason laboratory rankings do not
  carry over directly.
* Real repeatability, computed here from the TU Wien pilot file (10 conditions, 32
  measurements, 22 degrees of freedom): pooled standard deviation of repeated runs 0.79 wt%
  hydrocarbon gas (1.9 % relative), 0.89 gasoline, 0.32 LCO, 0.30 residue, 0.14 coke. These are
  used as the measurement noise of the simulated tests.

**The simulated world.** A "new catalyst" is the published kinetics with hidden changes:
activity, coke-making, gas-making and decay (log-normal, sd 0.25, 0.30, 0.25, 0.30), the decay
exponent (sd 0.05), each of the 50 rate constants (log-normal, sd 0.20) and each activation
energy (sd 4 kJ/mol, compensated at 969 °F). The last two cannot be described by four knobs;
their size is an assumption, so every result is repeated with them halved and doubled.
Operating window: riser 950–990 °F, feed preheat 580–650 °F, regenerator 1230–1280 °F, feed
150–180 lb/s, feed gravity 22–28 API. Yields: dry gas, LPG, gasoline, LCO, heavy, coke (wt% of
feed) at the settled unit.

**Task B — a new catalyst from a few test runs.** For each new catalyst 60 runs at random
conditions with noise; k = 3, 5, 10, 20, 40 shown, the rest hidden; error = mean absolute
error against the noise-free hidden yields, averaged over the six yields (wt%).
Methods: (1) old catalyst model, no data; (2) mean of the shown runs; (3) **simple rule: old
catalyst model + average shift of the shown runs**; (4) linear regression on the conditions;
(5) Gaussian process on the conditions; (6) ready-made TabPFN on the conditions (user's run);
(7) kinetic model calibrated on the shown runs with four knobs (activity, coke, gas, decay).
* B1 (technical): the direct settled-yield function agrees with the full dynamic unit within
  0.02 wt% on every yield at 20 random points.
* B2: a method "beats the simple rule" at a given k if its mean error over the catalysts is
  at least 10 % lower. Reported for every method and k, at the three mismatch sizes.
* Target for phase 3, fixed now: on a fresh set of catalysts (new seed) our method must be at
  least 15 % below the best phase-2 method at k = 5 and at k = 10, and must not be worse at
  k = 40.

**Task A — coke on regenerated catalyst between laboratory samples.** Five simulated
histories of 45 days (feed rate, weather, feed gravity, set-point moves, slow catalyst drift,
and a catalyst change-over in the test part). The laboratory gives one sample a day (error sd
0.01 wt%). Inputs: 23 routinely measured signals with noise (catalyst circulation is left
out: it is not measured on a real unit). Training: the daily samples of days 1–30. Test: every
5 minutes of days 31–45 against the true value; daily samples keep arriving.
Methods: (1) **simple rule: hold the last laboratory value**; (2) linear model, fixed;
(3) linear model with bias update at each new sample; (4) Gaussian process and gradient
boosting with bias update; (5) TabPFN with bias update (user's run).
* A1: a sensor is useful if its mean error is at least 30 % below the simple rule in at least
  4 of the 5 histories, and not above it during the change-over days.

### Phase 2 — changes made after the rule was written (all before any method was run, except the last)

1. **Size of the hidden changes reduced.** With the sizes first written, the mean yields of the
   simulated catalysts spread by 4.4 wt% (gasoline), 5.0 (LPG) and 6.5 (heavy), several times
   the differences between commercial catalysts. Sizes now: activity, coke, gas, decay 0.15;
   decay exponent 0.03; single reactions 0.10; activation energies 2 kJ/mol. Spread now 2.2 wt%
   gasoline, 2.8 LPG, 3.3 heavy, 0.7 coke.
2. **B1 is met only where the unit holds its set points.** Direct function against the full
   dynamic unit: gap at most 0.0001 wt% at the 6 of 20 random points (new catalyst and new
   conditions together, applied abruptly) where the unit kept its temperatures. Separately:
   13 of 16 random conditions held with the old catalyst; 9 of 16 new catalysts held at base
   conditions. Task B is therefore a statement about the riser at conditions fixed by the heat
   balance; whether the regenerator of this model can hold each point is not checked.
3. **The simulated regenerator loses its fire when coke-making falls by more than about 5–7 %**
   (first version of the histories: history 2 lost at −7 %, regenerator temperature 160 °F
   below set point). This is the partial-burn / full-burn boundary of a unit whose regenerator
   temperature is controlled by air only. The histories keep coke-making above −3 %; the
   catalyst change-over is +6 to +16 % or −2 to −5 %.

### Phase 2 — result (2026-11-17)

Files: `world.py`, `history.py`, `phase2.py`, `phase2_baselines.ipynb`, `out/phase2_b_m*.csv`,
`out/phase2_a.csv`, `out/phase2_a_redraws.csv`, `figures/fig2_baselines.png`.

**Task B.** 120 simulated catalysts, 2 random choices of shown runs each. Error of one test
run against the truth: 0.295 wt%. Mean error of the hidden runs, wt% (average of six yields):

| Method | 3 runs | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| old catalyst model, no data | 1.32 | 1.32 | 1.32 | 1.32 | 1.32 |
| mean of shown runs | 0.66 | 0.62 | 0.58 | 0.56 | 0.56 |
| **simple rule: old model + shift** | **0.196** | **0.159** | **0.126** | **0.099** | **0.088** |
| linear on conditions | 0.60 | 0.48 | 0.26 | 0.16 | 0.11 |
| Gaussian process on conditions | 0.59 | 0.45 | 0.30 | 0.22 | 0.15 |
| kinetic model, 4 knobs calibrated | 0.54 | 0.53 | 0.53 | 0.52 | 0.52 |

Standard error of the simple-rule row 0.003–0.005. No method beats the simple rule at any k
(B2): the learners without the model are 3.0 and 2.8 times worse at 5 runs and 2.1 and 2.4
times worse at 10; the calibrated kinetic model does not improve with more runs because four
knobs cannot follow the hidden changes of single reactions. With those changes halved the
order is the same (simple rule 0.153 at 5 runs, calibrated model 0.31); doubled, the simple
rule is 0.184 at 5 runs and the linear model reaches it only at 40 runs (0.110 against 0.117).
By yield at 5 runs the simple rule errs by 0.34 wt% gasoline, 0.20 LPG, 0.16 heavy, 0.12 LCO,
0.08 dry gas, 0.05 coke.
Reading: at few runs the simple rule is limited by test-run noise (0.295/√5 = 0.13 of its
0.159); at many runs by the part of a catalyst's response to conditions that differs from the
old catalyst (floor about 0.09).
TabPFN: to be entered from the user's run (cell 6 of the notebook).
**Phase 3 target (as fixed above):** on fresh catalysts, at least 15 % below the simple rule
at 5 and 10 runs — with the numbers of this set that is 0.135 and 0.107 wt% — and not worse
at 40 runs.

**Task A.** Five histories of 45 days; coke on regenerated catalyst between 0.18 and 0.91 wt%
(mean level in the test part 0.27–0.54). Mean error on the test days, wt%:

| Method | history 1 | 2 | 3 | 4 | 5 | mean |
|---|---|---|---|---|---|---|
| **simple rule: hold the last laboratory value** | 0.0186 | 0.0175 | 0.0382 | 0.0108 | 0.0304 | 0.0231 |
| Gaussian process + bias update | 0.0129 | 0.0102 | 0.0189 | 0.0131 | 0.0204 | 0.0151 |
| gradient boosting + bias update | 0.0150 | 0.0119 | 0.0328 | 0.0107 | 0.0314 | 0.0204 |
| linear + bias update | 0.0232 | 0.0093 | 0.0192 | 0.0142 | 0.0803 | 0.0293 |
| linear, fixed | 0.0173 | 0.0090 | 0.0175 | 0.0090 | 0.1723 | 0.0450 |

On this draw the Gaussian process with bias update met A1 (30 % better in 4 of 5 histories,
not worse in the change-over days in 5 of 5). **Repeated with the measurement noise and the
laboratory errors drawn again 10 times, it met the "4 of 5" condition in 2 of 10**; its mean
gain on the simple rule was 33 % (5 % to 44 %). Verdict: A1 not met as a stable result; the
sensor is better than holding the laboratory value by about a third on average, not in every
history (in the quietest one, history 4, holding the laboratory value is better). The linear
models fail when the coke level leaves the training range (history 5).
Its error (0.015 wt%) is close to the laboratory error itself (0.01 wt%).

**Gaps for phase 3.** Task B: the noise-limited small-k end (a learner that knows in advance
how catalysts differ can average the noise better than six free shifts) and prediction outside
the tested conditions (the simple rule relies on the old catalyst's slopes). Task A: a sensor
that keeps its gain in every history (physics of the regenerator as features, retraining as
samples arrive).

## 7. Phase 3 — our method on the simulator, task B (rule written 2026-11-17 before any run)

**Idea.** The simple rule gives each of the six yields its own free shift and keeps the old
catalyst's response to conditions. Two things are wasted: (i) catalysts do not differ in six
independent ways — a more active catalyst moves gasoline, LPG and heavy together — so the
noise of a few runs can be averaged across yields; (ii) a new catalyst also responds
differently to temperature and catalyst-to-oil ratio, and that difference is related to its
shifts. Both are learnt in advance from simulated catalysts.

Candidates (chosen on development catalysts, seeds 3000–3059, never on the test set):
* **P — pre-trained learner.** 1 500 simulated catalysts (seeds from 100 000). For each, the
  difference from the old catalyst over the operating window is written as a small set of
  numbers (level and slopes of each yield; linear or quadratic basis). Their mean and joint
  spread across the 1 500 catalysts are the prior. For a new catalyst the k noisy runs update
  this prior in closed form (Gaussian); the result is a prediction and a range for every yield
  at every condition.
* **K — kinetic model with all constants free but tied by a prior** (activity, coke, gas,
  decay, decay exponent, 50 rate constants, 50 activation energies; fitted to the k runs with
  the generator's spread as prior). The physics/hybrid family.
* **E — average of P and K.**
The ready-made tabular model on the difference from the old model (TabPFN on residuals) is the
foundation-model candidate; it runs on the user's machine.

**Test, opened once with the frozen choice:** 120 fresh catalysts (seeds 5000–5119), same
protocol as phase 2 (60 runs, k shown at random, 2 repetitions).
* **B-target (fixed in phase 2):** error at least 15 % below the simple rule at k = 5 and at
  k = 10, and not worse at k = 40.
* **B3 — outside the tested conditions:** shown runs drawn only from the middle of the window
  (central 40 % of every variable), hidden runs over the whole window. Target: at least 15 %
  below the simple rule at k = 5 and k = 10.
* **B4 — the range is honest:** the 90 % range contains the true hidden yield in 85–95 % of
  cases at k = 5 and k = 10.
* **B5 — which runs to make:** runs chosen in advance by the method (those that shrink its
  average range most) against runs chosen at random, both predicted by the same method.
  Target: at least 10 % lower error at k = 5 and k = 10.
* **B6 — wrong expectations:** the same frozen method on catalysts that differ from what it
  was pre-trained on (single-reaction changes halved, doubled; all differences doubled), 60
  catalysts each. Requirement: never worse than the simple rule at k = 5 and k = 10; the gain
  is reported.
The coke sensor (task A) is phase 3b; its rule is written before its runs.

### Phase 3 — result (2026-11-17)

Files: `phase3.py`, `phase3_fewshot.ipynb`, `out/phase3_*.csv`, `figures/fig3_our_method.png`.

**What the pre-training found.** Across 1 500 simulated catalysts, 93 % of the spread of the
difference from the old catalyst lies in two directions and 99.4 % in five (out of 126 numbers).
The quadratic basis leaves out at most 0.002 wt%; the linear one at most 0.014 wt%.

**Choice on the development catalysts (60).** P, K and E were equal to the third decimal
(0.104 wt% at 5 runs, 0.078 at 10, against 0.160 and 0.126 for the simple rule). Frozen
choice: **P, quadratic basis** — closed form, gives a range, and at test time needs only the
old model's predictions, not the kinetic network.

**Test: 120 fresh catalysts.** Mean error of the hidden runs, wt%:

| Method | 3 runs | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|
| simple rule: old model + shift | 0.199 | 0.165 | 0.131 | 0.104 | 0.090 |
| old model + linear correction | 0.232 | 0.227 | 0.172 | 0.108 | 0.080 |
| linear on conditions | 0.601 | 0.486 | 0.270 | 0.168 | 0.115 |
| **P: pre-trained learner (ours)** | **0.143** | **0.111** | **0.085** | **0.059** | **0.044** |
| K: kinetic model, tied constants | 0.142 | 0.110 | 0.084 | 0.058 | 0.044 |
| E: average of P and K | 0.142 | 0.110 | 0.084 | 0.058 | 0.044 |

* **B-target met:** 32.6 % below the simple rule at 5 runs (standard error 2.0; better on 95 %
  of the catalysts), 35.1 % at 10 runs (2.2; 97 %), 51 % at 40 runs. Five runs with our method
  (0.111) are worth about fifteen with the simple rule (0.131 at 10, 0.104 at 20). By yield at
  5 runs: gasoline 0.195 against 0.361 wt%, LPG 0.172 against 0.211, heavy 0.119 against 0.152,
  dry gas 0.025 against 0.083, coke 0.047 against 0.054.
* **B3 met:** runs only from the middle of the window: 29.7 % below the simple rule at 5 runs
  (se 1.9), 32.8 % at 10 (se 2.2). In this window the simple rule is not hurt by predicting
  outward (0.160 and 0.128), so this protocol was not a harder test than the random one.
* **B4 met:** the 90 % range contains the truth in 89.2 % of cases at 5 runs and 89.4 % at 10;
  its half-width is 0.23 and 0.17 wt%.
* **B5 not met:** runs planned by the method against random runs, 120 catalysts: 1.2 % lower
  error at 5 runs (se 4.6) and 6.0 % at 10 (se 4.0); better on 52 % and 58 % of the catalysts.
  A test plan chosen this way is not distinguishable from random runs.
* **B6 met:** single-reaction changes halved: 34 % and 36 % below the simple rule at 5 and 10
  runs; doubled: 36 % and 40 %; all differences doubled: 43 % and 50 %. Never worse. The range,
  however, becomes too narrow when catalysts differ more than expected: coverage 87 % and 86 %
  (single-reaction changes doubled), 84.5 % and 83 % (all differences doubled).
* TabPFN on the difference from the old model: to be entered from the user's run.

**What this does and does not show.** The pre-trained learner and the test catalysts come from
the same simulator, so this is the method working when its expectations are right, and (B6)
when they are off by a factor of two. K, which knows the kinetic network, gives the same
accuracy: in this world all the gain comes from knowing how catalysts differ, not from the
form of the learner. Whether simulated catalysts teach the right expectations for real ones
is decided in phases 4 and 5.

**Gap for the next step.** The real files: the 15 pilot points (naphtha, wide temperature
range) and the TU Wien pilot runs (VGO with bio-oil). There is no kinetic model of those
units, so the "old model" must itself be learnt from the base-case runs; the pre-trained
prior has to be rebuilt in terms of their variables.

## 8. Phase 4 — the real pilot data (rule written 2026-11-18 before any method was run)

**What was seen while reading the files (no method run).**
* The 15 real pilot points (naphtha; repository of the *Nature Communications* work, MIT):
  one feed; three conditions vary (condition 1: 40–250; condition 2: 560–689; condition 4:
  3.5–5.8; their names are not given in the repository); 10 outputs = product distribution
  (gas, LPG, gasoline, diesel, coke; sums to 100) and gasoline composition (n-paraffins,
  iso-paraffins, olefins, naphthenes, aromatics; sums to 100), reported to 0.1.
* Two pairs of runs have almost the same conditions (runs 1 and 10: 40 / 680 / 5.6 and 5.8;
  runs 6 and 11: 70 / 678 and 680 / 5.6 and 5.5) and differ by up to 2.0 wt% LPG and 2.6 wt%
  olefins.
* The laboratory file of that work (10 000 simulated rows) does not overlap the pilot
  conditions (condition 2: 377–495 against 560–689; condition 1 constant; condition 3: 8–39
  against 3.6) and has a different feed in almost every row (9 001 feeds). It cannot serve as an
  "old model" at pilot conditions, and it has no groups of runs to pre-train on as in phase 3.
  What it can give: which combinations of the ten outputs move together when conditions change.
* The 982 pilot rows used for training in that work are generated, not measured.
* TU Wien file: VGO base case at 530 °C (3 runs) and 550 °C (4 runs), four bio-oil blends at
  both temperatures; no catalyst-to-oil ratio given.

**Part A — the 15 pilot points.** Protocol: k = 5, 8, 11 runs shown at random (300 splits each)
and leave-one-out; error = mean absolute error over hidden runs and the ten outputs.
Candidates, all fixed now (15 points leave no development set, so all are reported, none is
picked afterwards):
* M — **simple rule: mean of the shown runs.**
* L — linear ridge per output, strength by inner leave-one-out (0.1 … 1000).
* G — Gaussian process with smoothness set in advance (length 2 in standardised conditions,
  half of the spread treated as noise).
* S — **ours for this file: directions from simulation.** From the laboratory simulation, the
  two combinations of the ten outputs that conditions move most (feed held fixed by its first
  20 components). The pilot runs then estimate only how far the unit moves along these two
  combinations with each condition (6 numbers instead of 30; ridge, inner leave-one-out).
* R — the same with the two combinations taken from the shown pilot runs (no simulation).
Rules:
* A1 (noise): single-run error estimated from the two near-repeat pairs, mean |difference|/√2.
  Thin evidence, stated as such.
* A2 (is the published 0.3 wt% a prediction?): the nearest generated row is looked up for
  each of the 15 points. If that lookup gives 0.35 wt% or less, the published figure is
  reproduced without any model.
* A3: S "beats the simple rule" if its error is at least 10 % lower at k = 8 and in
  leave-one-out, and the paired difference over the splits at k = 8 exceeds twice its standard
  error. The same test is reported for L, G and R.

**Part B — the TU Wien runs (VGO).**
* B1 (is the simulator's temperature response realistic?): yields of the published model at
  986 °F and 1022 °F (530 and 550 °C; the upper one is outside the window used so far), at
  fixed catalyst-to-oil ratio and with the unit's heat balance, against the measured change
  of the base case. Requirement: same sign for gas, gasoline, LCO, residue and coke; size
  within a factor of two wherever the measured change exceeds twice its standard error.
* B2 (does "old + shift" hold in a real unit?): each blend at one temperature is predicted
  from the base case at both temperatures and the same blend at the other temperature
  (8 predictions, five yields). Its error is compared with what the repeat scatter alone
  would give.

### Phase 4 — result (2026-11-18)

Files: `phase4.py`, `phase4_real_data.ipynb`, `data/pilot15_real.csv`, `data/pilot_generated.csv`,
`data/lab_simulated_bulk.csv` (made by `phase4.prepare` from the repository), `out/phase4_show_k.csv`,
`figures/fig4_real_data.png`.

**Part A — the 15 real pilot points.**
* A1: the two near-repeat pairs differ by 0.52 and 0.96 wt% on average over the ten outputs;
  estimated single-run error 0.52 wt% (LPG 1.1, olefins 1.3, gasoline 0.6). Two pairs only.
* A2: the nearest generated row reproduces the 15 points to **0.294 wt%** (982 generated rows;
  14 of the 15 points have a generated row within 1 % of the range; with the 48 training rows
  alone 0.319). The generated rows lie on the same three lines of conditions as the real runs
  and form a smooth surface (next to both runs of a near-repeat pair they give the same
  values). The published 0.3 wt% is therefore reproduced by a lookup with no model: it measures
  how closely a surface built around these runs passes them, not the error on runs that were
  not seen.
* A3, mean error of the hidden runs, wt%:

| Method | 5 shown | 8 | 11 | 14 (leave one out) |
|---|---|---|---|---|
| M — simple rule: mean of shown runs | 0.602 | 0.588 | 0.573 | 0.571 |
| L — linear ridge | 0.601 | 0.578 | 0.544 | 0.531 |
| G — Gaussian process, preset smoothness | 0.576 | 0.547 | 0.525 | 0.514 |
| S — directions from simulation (ours) | 0.592 | 0.560 | 0.530 | 0.526 |
| R — directions from the shown runs | 0.611 | 0.578 | 0.543 | 0.519 |

  **A3 not met:** S is 4.7 % below the simple rule at 8 runs and 8.0 % in leave-one-out
  (required 10 %); in leave-one-out the difference is 1.0 standard error. G: 6.9 % and 10.1 %
  (1.6 standard errors). The splits at k = 5, 8, 11 overlap, so their standard errors are not
  used for a verdict. With 14 runs shown every method ends between 0.51 and 0.53, the level of
  the run-to-run scatter (0.52): on this file nothing can be shown beyond that, and 15 points
  do not separate the methods. The simulation directions help only when runs are few (S
  against R: +1.6 against −1.6 % at 5 runs, 4.7 against 1.7 % at 8), in the direction of
  phase 3 and too small to count.

**Part B — the TU Wien runs (VGO; 10 conditions, 32 measurements).**
* B1, change of yield from 530 to 550 °C, wt%:

| Yield | measured (standard error) | simulator, fixed catalyst-to-oil | simulator, heat balance |
|---|---|---|---|
| gas | +6.20 (0.43) | +5.73 | +5.88 |
| gasoline | −4.40 (0.28) | −1.52 | −1.53 |
| LCO | −1.77 (0.11) | −0.68 | −0.71 |
| residue | −0.23 (0.43) | −4.07 | −4.19 |
| coke | +0.17 (0.06) | +0.55 | +0.55 |

  **B1 not met:** the sign agrees for all five; the size is within a factor of two only for
  gas (gasoline and LCO 2.6–2.9 times too small, coke 3.2 times too large). The simulator
  makes its extra gas from heavy material (its residue at 986 °F is 15.5 wt% against 4.3
  measured); the real unit, already at 83–85 % conversion, makes it from gasoline. The
  simulator's slopes are not those of this unit.
* B2, "old + shift" across temperature in the real unit (4 blends; predicting 550 from 530 and
  the reverse give the same absolute error): mean error 0.82 wt% against 0.39 expected from
  the repeat scatter alone, and 0.95 with no shift at all. For one bio-oil the rule is within
  the scatter (0.31 and 0.56 against 0.31 and 0.63); for the other it is wrong by 1.2 wt%
  (gas 2.2–2.5, gasoline 1.0–2.1). In a real unit a new feed changed the response to
  temperature by several times the noise.

**What phase 4 says about phase 3.**
1. The gain of phase 3 (a third) is established in simulation only. The public real files are
   too small and too noisy to confirm or refute it.
2. Two assumptions of the simulated world are weaker than they looked: the simulator's own
   response to conditions is not realistic for a real VGO unit (B1), and real slopes change
   with the feed far more than the slopes of our simulated catalysts did (B2 against B3 of
   phase 3, where the simple rule lost nothing outside the tested conditions).
3. Consequence for the method: the "old model" has to be learnt from the unit's own base-case
   runs, and the pre-training world must allow slopes to differ much more.

## 9. Phase 5a — the method repaired before the blind test (rule written 2026-11-18 before any run)

Two weaknesses from phase 4, and the repair of each:
1. **The old model was the simulator itself.** Now it is learnt from the unit's own data: 60
   noisy runs of the old catalyst at random conditions, quadratic ridge per yield. Both the
   simple rule and our method use this learnt old model; our ranges include its uncertainty.
2. **Simulated catalysts differed little in their response to conditions.** The world gets a
   slope factor that multiplies the spread of activation energies and of the decay exponent
   (×1 = phase 3, ×2, ×4). Yardstick from real data: in the TU Wien runs a change of feed
   changed the response of gasoline to 20 °C by 1–2 wt%. The factor whose spread between
   catalysts of that response is closest to 1 wt% is called the hard world.
   The method is always pre-trained at ×1 and tested at ×1, ×2 and ×4, because the real spread
   is not known in advance. To cope, it may widen its own expectations from the shown runs:
   **v2 = P with two scale factors (levels, slopes) on the prior spread, chosen by the
   likelihood of the shown runs** (grid 1–8, mild preference for 1). Variants compared on
   development catalysts (seeds 8000–8059): v1 (fixed), one common scale, two scales.

Test on fresh catalysts (seeds 9000–9119), k = 3, 5, 10, 20, 40, random runs and runs from
the middle of the window:
* R1: at ×1 with the learnt old model, at least 15 % below the simple rule at k = 5 and 10.
* R2: at ×2 and ×4, never worse than the simple rule nor than "old model + linear correction"
  (which lets every slope change freely) at any k, in both protocols.
* R3: the 90 % range contains the truth in 85–95 % of cases at k = 10 and 20, in all three
  worlds.
* Reference, not a rule: the same method pre-trained in the matching world.

### Phase 5a — changes to the rule before any method was run

* The slope factor now multiplies the activation-energy spread only. Applied to the decay
  exponent as well, a factor of 8 gave meaningless yields.
* Measured spread between catalysts of gasoline's response to 20 °C: 0.50 wt% at ×1, 0.67 at
  ×3, 1.05 at ×6. The worlds tested are therefore ×1, ×3 and ×6 (hard world, closest to the
  1 wt% yardstick) instead of ×1, ×2, ×4.

### Phase 5a — result (2026-11-18)

Files: `phase5.py`, `scout.py`, `phase5_repaired.ipynb`, `out/phase5_*.csv`,
`figures/fig5_repaired_method.png`.

An old model learnt from 60 noisy runs is itself wrong by 0.135 wt% on average (0.078 with 200
runs, 0.05 with 600). Every method inherits this error.
Development catalysts: the three variants were within 0.003 wt% of each other at 5 and 10
runs; v2 (two scales) is kept, as declared.

Test, 120 fresh catalysts, random runs, mean error wt%:

| World | Method | 3 runs | 5 | 10 | 20 | 40 |
|---|---|---|---|---|---|---|
| ×1 | simple rule: learnt old model + shift | 0.247 | 0.216 | 0.191 | 0.175 | 0.166 |
| ×1 | learnt old model + linear correction | 0.267 | 0.264 | 0.214 | 0.154 | 0.124 |
| ×1 | **ours, v2** | 0.195 | 0.172 | 0.150 | 0.131 | 0.122 |
| ×6 | simple rule | 0.271 | 0.240 | 0.215 | 0.201 | 0.193 |
| ×6 | learnt old model + linear correction | 0.286 | 0.282 | 0.224 | 0.162 | 0.130 |
| ×6 | ours, v1 (fixed expectations) | 0.223 | 0.201 | 0.178 | 0.158 | 0.143 |
| ×6 | **ours, v2** | 0.221 | 0.197 | 0.169 | 0.144 | 0.127 |
| ×6 | reference: pre-trained in the matching world | 0.211 | 0.185 | 0.154 | 0.133 | 0.123 |

* **R1 met:** at ×1 with the learnt old model, 20.2 % (standard error 1.6) and 21.3 % (1.5)
  below the simple rule at 5 and 10 runs; with runs from the middle of the window 16.5 % and
  17.4 %. The gain of phase 3 (33–35 %, old model known exactly) is reduced to about a fifth
  because the old model's own error is shared by all methods. With 200 old runs: 24.7 % and
  28.8 %.
* **R2 met:** at ×3 and ×6, in both protocols and at every k, v2 is below the simple rule (by
  13.6–34.2 %) and below the linear correction (by 2.0–56 %; at 40 random runs the margin is
  2 %, standard error 1.2).
* **R3 met in part:** coverage of the 90 % range at 10 and 20 runs: ×1 0.89 and 0.91 (random),
  0.87 and 0.87 (middle); ×3 0.88 and 0.90, 0.85 and 0.86; ×6 0.86 and 0.89 (random) but
  **0.81 and 0.81 with runs from the middle of the window**. When catalysts differ much more in
  slope than expected and the runs do not span the window, the range is too narrow.
* Widening recovers part of what a wrong expectation costs: at ×6 and 10 runs 0.169 against
  0.178 (fixed) and 0.154 (matching world); at 40 runs 0.127 against 0.143 and 0.123.

**Fifth limit of the open simulator, found while preparing the blind test.** Yields hardly
respond to the catalyst-to-oil ratio: from 2 to 12, conversion moves from 75.0 to 75.5 wt% and
coke from 3.82 to 3.83 (in the source model the space velocity of the riser is computed from
the gas flow, not from the catalyst flow). In a real unit conversion depends strongly on it.
Consequences: (i) in phases 2, 3 and 5a the two conditions that act only through that ratio
(feed preheat, regenerator temperature) were nearly inert, so the effective conditions were
riser temperature, feed rate and feed gravity; (ii) the simulator cannot translate a
laboratory test into the heat-balanced unit, where a catalyst that makes less coke circulates
more and converts more. A simulator-based translator was written, failed on this, and was
dropped before the blind file was opened.

## 10. Phase 5b — the blind test (rule written 2026-11-18; outcome tables not opened)

Source: Stratiev et al., *ACS Omega* 2021 (CC BY-NC-ND: analysed and cited; its tables are not
redistributed with the public repository). Read so far, through a filter that returned table
captions, headers, row labels and the list of tested combinations only: laboratory ACE tests
at 527 °C, six catalyst-to-oil ratios 4.3–7.3; 13 combinations = catalysts G, B, C on three
gas oils, and catalysts D, C on two refinery feeds; per combination the apparent second-order
constant, R², Δ coke and conversion at C/O 7.3 (Table 3); yields at constant conversion or
constant coke (Tables 4–10); commercial unit: catalysts B and C on the same feed at constant
coke (Table 11) and five catalyst systems with yields, conversion, Δ coke and catalyst-to-oil
ratio (Table 12); catalyst and feed properties (Tables 1–2).

**What this file can and cannot test.** It has no runs of one catalyst at varied conditions,
so the pre-trained learner of phases 3 and 5a cannot be tested on it. It can test the
catalyst-selection idea: from laboratory numbers, the order of catalysts in the commercial
unit, with a range.

**Frozen procedure** (`scout.py`). Inputs: Table 3 only (k and Δ coke of the 13
combinations), plus the commercial conversion of catalyst C as the level. For each catalyst,
log-ratios to catalyst C on the same feed, averaged over feeds; standard error from the
feed-to-feed spread pooled over catalysts (5 degrees of freedom).
* Rule Z: catalysts do not differ.
* **Rule A (simple rule, constant catalyst-to-oil ratio):** order by ln k.
* **Rule B (constant coke: the heat balance fixes the coke burnt, so the ratio is proportional
  to 1/Δ coke):** order by ln k − ln Δ coke; predicted change of conversion from second-order
  kinetics; 90 % range from the standard error. Rule B is established refinery practice, not
  ours; what is added is the range and the probability of each order.

**Scores, fixed now.**
* M1: the six pairs among B, C, D, G ordered by commercial conversion (Table 12): pairs right
  under A and under B. "The heat-balance rule is supported" if B gets at least 5 of 6 and more
  than A.
* M2: mean absolute error of the predicted conversion differences from C (B, D, G) under Z, A
  and B.
* M3: Table 11 (B against C, same feed, constant coke — the cleanest comparison): sign and
  size under rule B.
* M4: order of Δ coke in the unit against the laboratory (six pairs), and order of the
  catalyst-to-oil ratio in the unit against 1/Δ coke of the laboratory.
* M5: how many of the four commercial conversion differences (three from Table 12, one from
  Table 11) fall inside the 90 % range of rule B.
* Secondary, low power: leave-one-combination-out on Table 3 (ln k and ln Δ coke), additive
  model against the additive model with pooled effects.
* Descriptive, expected signs stated now: over the five feeds of catalyst C, k rises with the
  Kw factor and Δ coke rises with Conradson carbon.
* If Table 12 turns out to be the output of a planning model and not plant measurements, only
  Table 11 counts as commercial evidence. The D + ZSM-5 case has no laboratory test and is
  left out.
With four catalysts this can support or contradict the rule; it cannot prove it.

### Phase 5b — result of the blind test (opened once, 2026-11-18)

Files: `blind.py`, `phase5b_blind.ipynb`, `figures/fig6_blind_test.png`; the typed tables are
in `private/` (not in the public repository). Two independent reads of the tables agreed, and
the tables are internally consistent (laboratory conversion follows from the kinetic constant
at a space velocity of 16.4 h⁻¹; unit conversion, Δ coke and catalyst-to-oil ratio follow from
the unit yields). Table 12 is plant data (coke yield 4.3 ± 0.1 wt% for all systems); periods
and feeds of the catalysts differ and are not given.

Laboratory log-ratios to catalyst C (mean over feeds): ln k −0.353 (B), −0.240 (D), +0.001
(G); ln Δ coke −0.464 (B), −0.466 (D), +0.025 (G).

* **M1 — not met.** Pairs ordered as in the unit by conversion: rule A 3 of 6, rule B 4 of 6
  (required: 5 and more than A). Unit conversions differ little: 69.3 (B), 70.4 (G), 70.8 (C),
  70.9 (D); three of the six pairs are 0.5 wt% apart or less.
* **M2 — both laboratory rules lose to "no difference".** Mean error of the predicted
  conversion difference from C: rule Z 0.67 wt%, rule B 2.73, rule A 4.00. The laboratory
  predicts differences several times larger than the unit showed (B: −7.8 under A, +2.3 under
  B, −1.5 in the unit; D: −5.2, +4.4, +0.1; G: 0.0, −0.5, −0.4).
* **M3 — sign right under B, wrong under A.** Same feed, constant coke (Table 11): B minus C
  +0.3 wt% in the unit; rule B +2.0 (range −1.1 to +4.8); rule A −7.1.
* **M4 — the heat-balance link holds in order.** Δ coke in the unit ordered as in the
  laboratory for 5 of 6 pairs (the miss is C against G, 0.67 against 0.66); the unit's
  catalyst-to-oil ratio ordered as 1/Δ coke of the laboratory for 6 of 6 pairs. In size the
  laboratory overstates: Δ coke ratio to C 0.63 (B) and 0.63 (D) in the laboratory, 0.88 and
  0.87 in the unit; the unit ran these two catalysts at 1.11 and 1.15 times the
  catalyst-to-oil ratio of C.
* **M5 — the range is too narrow.** 2 of the 4 commercial differences fall inside the 90 %
  range of rule B (B and D of Table 12 fall just outside).
* Secondary: leave-one-combination-out on Table 3, mean absolute error of the logarithm:
  additive 0.054 (k) and 0.181 (Δ coke); pooled 0.076 and 0.197; block mean 0.172 and 0.363.
  Pooling the effects made it worse; the plain additive model is the best of the three.
* Descriptive, signs as stated in advance: over the five feeds of catalyst C, rank correlation
  of k with the Kw factor +0.97, of Δ coke with Conradson carbon +0.90.

**Reading.** In this refinery the unit ran every catalyst to the same coke, and the catalysts
ended within 1.6 wt% of conversion of each other. What the laboratory numbers did carry over
is which catalyst makes less coke per pass and therefore circulates more. They did not predict
conversion: ranking by laboratory conversion at one catalyst-to-oil ratio (rule A) pointed the
wrong way in the cleanest comparison, and both rules predicted differences several times too
large. With four catalysts, different periods and different feeds, this contradicts neither
rule firmly and supports neither as a predictor of size.
Observation after opening, not a test: the laboratory log-ratios of Δ coke are about 3.5 times
those of the unit (−0.46 against −0.13).

## 11. Where the project stands after phase 5

| Claim | Evidence | Status |
|---|---|---|
| Open reactor–regenerator model reproduced in Python | 27 of 30 signals within 0.005 % over 7 days | established |
| A new catalyst from few test runs: pre-trained learner against "old model + shift" | simulation, 120 fresh catalysts; 33–35 % lower error with the old model known, 20–21 % with it learnt from 60 runs; holds when catalysts differ more than expected | established in simulation only |
| The same on real data | 15 pilot points: 5–8 %, not distinguishable; no public file has several catalysts with runs at varied conditions | not confirmed, not refuted |
| Honest range | 89 % coverage in simulation; 81 % in the hard world with runs from the middle; 2 of 4 in the blind test (different procedure) | partly |
| Which runs to make | 1 % and 6 %, within error | not obtained |
| Coke on regenerated catalyst between laboratory samples | phase 3b: 39 % below the simple rule on fresh histories (32–49 % over redraws), never worse in change-over; strict per-history condition 7 of 10 redraws (8 required) | obtained on average in simulation; strict condition missed by one |
| Catalyst order in the unit from laboratory numbers | order of Δ coke and circulation carried over (5/6, 6/6); conversion not predicted by raw laboratory rules; phase 6: consistent with two carry-over factors (0.5, 0.3) in one refinery, and useful in simulation when learnt with expectations | partly; hypothesis from one refinery |
| Published 0.3 wt% on the 15 pilot points | reproduced by nearest-row lookup (0.29); run-to-run scatter about 0.52 | audit finding |
| Limits of the open simulator | no response to catalyst-to-oil ratio; heat balance blind to coke; coke on regenerated catalyst does not lower activity; regenerator loses its fire at −5 to −7 % coke; temperature response 3 times off a real VGO pilot | documented |

## 12. Phase 3b — the coke sensor (rule written 2026-11-18 before any run)

Task as in phase 2: coke on regenerated catalyst every 5 minutes from routinely measured
signals, one laboratory sample a day. Phase 2 left a sensor (Gaussian process on 23 signals
with bias update) that was a third better than holding the last laboratory value on average
but met the condition in 2 of 10 redraws of the noise.

**Ideas, all tried on development histories only (the five histories of phase 2):**
1. *Physics as features.* In the regenerator model the coke on the catalyst sets how fast
   oxygen is used in the bed. Oxygen that survives the bed burns CO above it and shows as a
   temperature rise across the cyclones. So five physically shaped quantities replace the 23
   signals: ln ln(0.21 / oxygen leaving the bed), with that oxygen taken as flue-gas oxygen
   plus cyclone temperature rise / 32 700 °F; ln CO; 1000 / absolute regenerator temperature;
   ln air flow; ln feed flow.
2. *Retraining* with every new laboratory sample instead of training once.
3. *Pre-training on simulated units.* The map from the five quantities to coke is first learnt
   on other simulated units (their own combustion kinetics: the three rate constants of the
   regenerator multiplied by hidden factors, log-normal, sd 0.2; their own catalysts), where
   the true value is known every 5 minutes; the unit's own laboratory samples then correct it
   (bias update, and a correction learnt from the samples).
The best candidate on the development histories (mean error over 10 redraws of the noise) is
frozen.

**Test:** five fresh histories of 45 days (seeds 21–25), each from a unit with its own hidden
combustion factors, 10 redraws of measurement noise and laboratory error each. Training days
1–30, test days 31–45, as in phase 2.
* S1: error at least 30 % below "hold the last laboratory value" in at least 4 of the 5
  histories, in at least 8 of the 10 redraws.
* S2: during the change-over days not above the simple rule (mean over histories), in at
  least 8 of the 10 redraws.
* Reported: mean gain and its range over the redraws, for the frozen sensor, for the phase-2
  sensor and for each idea alone.

### Phase 3b — result (2026-11-18)

Files: `phase3b.py`, `phase3b_sensor.ipynb`, `out/phase3b_dev.csv`, `out/phase3b_test.csv`,
`figures/fig7_coke_sensor.png`. `fccsim.fcc` now takes the three combustion factors of a unit;
phase 1 reproduces as before.

**Development histories (the five of phase 2, 10 redraws).** Error below the simple rule:
physics features + Gaussian process + retraining 45.8 % (lowest redraw 37.5); retraining alone
(23 signals) 37.2 % (6.7); the phase-2 sensor 33.1 % (5.3); physics features, linear, once
18.7 % (−13.5). Pre-trained on eight other simulated units: 46 % *worse* than the simple rule
with bias update, 129 % worse with no laboratory sample. **Frozen: physics features, Gaussian
process, retrained with every laboratory sample, bias update.**

**Test: five fresh histories from units with their own combustion factors, 10 redraws.**

| Sensor | mean error, wt% | below the simple rule | lowest – highest redraw | S1: redraws with 4 of 5 histories |
|---|---|---|---|---|
| simple rule: hold the last laboratory value | 0.0183 | — | — | — |
| phase-2 sensor | 0.0136 | 25.7 % | −5.7 – 36.5 | 1 of 10 |
| idea 1 alone: physics features, linear, trained once | 0.0135 | 26.0 % | 14.0 – 37.0 | 1 of 10 |
| idea 2 alone: 23 signals, retrained | 0.0110 | 39.8 % | 19.8 – 46.8 | 7 of 10 |
| **ideas 1 + 2: our sensor** | **0.0111** | **39.1 %** | **31.7 – 49.1** | **7 of 10** |
| idea 3: pre-trained on other units + bias update | 0.0233 | −27.5 % | −41.2 – −14.9 | 0 of 10 |

* **S1 not met, by one redraw:** the condition "30 % better in at least 4 of the 5 histories"
  held in 7 of the 10 redraws; 8 were required. Over the 50 history-redraw cases the sensor
  is better than the simple rule in 49 and at least 30 % better in 37.
* **S2 met:** never worse than the simple rule in the change-over days (10 of 10 redraws);
  mean error there 0.0129 against 0.0237.
* Where the gain comes from: retraining with every sample (from 26 % to 39–40 %). The physics
  features do not raise the average; they make it steadier (lowest redraw 31.7 % against
  19.8 %).
* **Pre-training on other simulated units failed.** The relation between the signals and
  the coke level depends on the unit's own combustion factors; a map learnt on other units is
  worse than holding the laboratory value even after bias correction.
* The sensor's error (0.011 wt%) is about the laboratory error itself (0.01 wt%).
* Limits: simulator only; laboratory result assumed available at once; the simulated unit
  stays in partial burn.

## 13. Phase 6 — a heat-balanced unit model and catalyst selection on it (rule written 2026-11-18 before any run)

**Why.** The open simulator has no response to the catalyst-to-oil ratio and its heat balance
does not see coke (limits 2 and 5), so the idea "from laboratory numbers to the unit" could
not be tested on it. The blind test showed what carries over in a real refinery (order of
Δ coke and of circulation) and what does not (size of the conversion differences).

**Added to the research map (read 2026-11-18).**
* Heat balance of a unit, catalyst supplier note: coke yield (wt% of feed) = 100 × (heat taken
  by feed, diluent, recycle and reaction, BTU/lb feed) / (heat of combustion − heat to air −
  losses, BTU/lb coke); typical feed temperature 350–520 °F, reactor 970–990 °F.
* Patent US 7,767,075, worked example: reactor needs 620 BTU per lb of feed with feed at
  450 °F and products at 980 °F.
* Patent US 4,099,927: heat of combustion of coke in conventional operation about
  12 000 BTU/lb.
* PTQ Catalysis 2026: hydrogen in coke typically 6–8 wt%; about half of the Conradson carbon
  of the feed becomes coke.
* Catalyst-evaluation note: laboratory MAT time on stream 75 s against 3–5 s contact in a
  commercial riser; recommended practice is to heat-balance laboratory data with a kinetic
  model.
* From the files already in the project: the TU Wien VGO runs give conversion 88.0 % at
  530 °C and 90.0 % at 550 °C, i.e. an apparent activation energy of 56 kJ/mol for the
  second-order constant if the catalyst-to-oil ratio was the same.

**The model (`unit2.py`), four relations per lb of feed.**
1. Conversion, second order as in the laboratory: X/(100 − X) = K · activity · (C/O) ·
   exp[−E/R (1/T − 1/T_ref)], E = 56 kJ/mol.
2. Coke = Δ coke × (C/O); Δ coke is a property of catalyst and feed, as the laboratory tests
   show (coke proportional to C/O).
3. Riser: heat carried by the catalyst, (C/O) · c_cat · (T_regenerator − T_riser) = heat to the
   feed + heat of cracking × conversion + steam and losses.
4. Regenerator: coke × (heat of combustion − heat to air − losses) = heat carried by the
   catalyst.
Constants: c_cat 0.275 BTU/lb·°F, coke with 7 % hydrogen burnt completely (16 750 BTU/lb),
14.5 lb air per lb coke entering at 350 °F, heat of cracking 250 BTU per lb converted, feed
0.75 BTU/lb·°F, steam and losses 45 BTU/lb feed — chosen so that the worked example above
(450 °F, 980 °F) needs 620 BTU/lb. Calibrated to one point: catalyst C in the refinery of the
blind file (conversion 70.8 %, C/O 6.6, coke 4.4 %), riser at 527 °C; the feed temperature is
the one number solved for.

* **U1 (the model behaves like a unit).** (i) The base point is reproduced. (ii) Signs, stated
  now: riser hotter → conversion, C/O, coke and regenerator temperature up; feed hotter →
  C/O, conversion and coke down; Δ coke lower → regenerator colder, C/O up, conversion up;
  activity higher → conversion up. (iii) Regenerator temperature of the base point between
  1 250 and 1 350 °F; solved feed temperature inside 350–520 °F.
* **U2 (consistency with the opened refinery data — not a test, the numbers have been seen).**
  Hypothesis from the blind test: laboratory log-ratios carry over multiplied by a factor
  (one for activity, one for Δ coke). For each of B, D, G the two factors are fitted on the
  other two catalysts and the model predicts its conversion difference, C/O ratio and Δ coke
  ratio. Reported next to rules Z, A, B.
* **U3 (catalyst selection in simulation; outcome not known).** 2 000 simulated refineries;
  each has its own two carry-over factors (log-normal around 0.5 and 0.3, sd 0.35, anchored on
  the one real refinery), n = 0, 1, 2, 3, 5 past catalyst changes on record (laboratory
  numbers and unit outcome, both noisy: laboratory 0.03 and 0.10 in log, unit conversion
  1.0 wt%, C/O and Δ coke 3 %; catalyst-specific deviation 0.03 in log), and one new catalyst
  to judge. Truth = the model. Methods: Z; A; B (factors = 1); B-cal (factors fitted on the
  refinery's own n changes); **ours: the same with expectations learnt from other simulated
  refineries and updated by the n changes, with a range and a probability of "better".**
  Scores: mean error of the predicted conversion difference; share of right better/worse
  calls when the true difference exceeds 0.5 wt%; coverage of the 90 % range.
  Requirements: ours at least 15 % below B-cal at n = 1 and n = 2 and not worse at n = 5;
  below Z from n = 1; coverage 85–95 % at n = 1, 2, 5. Wrong expectations (refineries centred
  on 0.8 and 0.6 instead of 0.5 and 0.3): reported; requirement: not worse than B-cal from
  n = 2.

### Phase 6 — result (2026-11-18)

Files: `unit2.py`, `phase6_unit_model.ipynb`, `out/phase6_selection*.csv`,
`figures/fig8_unit_model.png`.

**U1 — met, with one value at the edge.** The base point is reproduced (conversion 70.8, C/O
6.6, coke 4.4). Regenerator 1 293 °F. The solved feed temperature is 520.1 °F, at the upper
edge of the cited typical range (350–520). At 450 °F feed and 980 °F riser the model needs
619.5 BTU/lb (worked example: 620). All signs as stated:

| Change | conversion | C/O | coke, wt% | regenerator, °F |
|---|---|---|---|---|
| base | 70.80 | 6.60 | 4.40 | 1 293 |
| riser 10 °F hotter | 72.45 | 6.75 | 4.50 | 1 302 |
| feed 50 °F hotter | 69.21 | 6.12 | 4.08 | 1 293 |
| Δ coke 10 % lower | 72.95 | 7.34 | 4.40 | 1 264 |
| activity 10 % higher | 72.91 | 6.66 | 4.44 | 1 293 |

In this model the regenerator runs hotter than the riser by an amount fixed by Δ coke alone,
and conversion responds to C/O (59.5 % at 4, 70.8 % at 6.6, 78.6 % at 10 with nothing else
changed) — the two things the open simulator lacks.

**U2 — consistency with the refinery data (numbers already seen; not a test).** Carry-over
factors fitted on the other two catalysts: activity 0.57, 0.49, 0.51; Δ coke 0.30, 0.26, 0.28
(for B, D, G left out). Predicted against observed:

| Catalyst | conversion − C, unit | rule A | rule B (factors 1) | with carry-over factors | C/O ÷ C, unit | with factors |
|---|---|---|---|---|---|---|
| B | −1.5 | −7.8 | +1.8 | −1.7 | 1.11 | 1.13 |
| D | +0.1 | −5.2 | +4.2 | −0.1 | 1.15 | 1.12 |
| G | −0.4 | 0.0 | −0.5 | −0.1 | 0.97 | 0.99 |

Mean error of the conversion difference: Z 0.67, A 4.00, B 2.49, with factors 0.21 wt%; of the
C/O ratio: Z 9.6 %, B 29.1 %, with factors 2.6 %. Reading: about half of a laboratory
difference in activity and under a third of a difference in Δ coke showed up in this unit,
and the same two factors fit both informative catalysts. Limits: catalyst G differs from C
by almost nothing, so this rests on B and D predicting each other; the numbers were known
before the hypothesis was written; one refinery.

**U3 — met as written.** 2 000 simulated refineries, error of the predicted conversion
difference, wt%:

| Method | 0 past changes | 1 | 2 | 3 | 5 |
|---|---|---|---|---|---|
| Z: no difference | 3.23 | 3.20 | 3.20 | 3.21 | 3.28 |
| A: laboratory, same C/O | 2.72 | 2.82 | 2.77 | 2.76 | 2.71 |
| B: laboratory at heat balance, factors 1 | 4.75 | 4.84 | 4.83 | 4.81 | 4.86 |
| B-cal: factors fitted on the refinery's own changes | — | 2.64 | 1.78 | 1.48 | 1.27 |
| **ours: expectations from other refineries, updated** | **1.42** | **1.31** | **1.26** | **1.21** | **1.16** |

Ours is 50.4 % below B-cal at one past change, 29.4 % at two, 8.2 % at five; below Z from
zero; the 90 % range holds the truth in 90, 89 and 88 % of cases at 1, 2, 5; right
better/worse calls 91–93 % (B-cal 86–92 %).
Change to the baseline after the first run, in its favour: a fitted factor is kept between 0
and 1.5 (unbounded, B-cal gave 5.33 at one change).

**Variant added after the first run, with the reason.** In the real refinery the less active
catalysts also made less coke (laboratory log-ratios −0.35/−0.46, −0.24/−0.47, 0.00/+0.02),
and the two effects cancel in a heat-balanced unit. With that link in the simulated catalysts
(correlation 0.8) the true differences are smaller (1.88 wt% on average instead of 3.22) and
the order of the rules becomes that of the real refinery: Z 1.88, B 3.2–3.4, A 3.4–3.5.
Ours: 1.39, 1.27, 1.24, 1.17, 1.13 at 0, 1, 2, 3, 5 past changes — 26–41 % below Z and 47, 27,
18, 8 % below B-cal (2.41, 1.69, 1.43, 1.22); right calls 79–85 %; coverage 89–91 %. Fitting
the factors on the refinery's own record alone beats "no difference" only from the second or
third change.

**Wrong expectations — requirement not met.** Refineries centred on 0.8 and 0.6 while the
method expects 0.5 and 0.3: against B-cal +21.6 %, +5.9 %, +1.1 % and **−5.3 %** at 1, 2, 3, 5
past changes (independent catalysts); with the link +32, +18, +13, +5 %. The range is too
narrow: 61–82 % and 73–86 % coverage. Still 48–69 % below Z.

**What phase 6 does and does not show.** It shows a compact unit model with the two missing
couplings; that one refinery's four catalysts are consistent with "laboratory differences
carry over in part, by two factors"; and, in a simulated world built on those numbers, that
raw laboratory rules are worse than assuming no difference, that a refinery's own record
becomes useful after two or three catalyst changes, and that expectations brought from other
refineries make the first change useful — if those expectations are about right. It does not
show that other refineries have factors near 0.5 and 0.3: that needs laboratory and unit
numbers from more refineries.

## 14. All phases rerun by the user (Colab, 2026-11-19), compared number by number

Eight notebooks (phases 1, 2, 3, 3b, 4, 5a, 5b, 6), simulator version 2026-11-18a, the optional
TabPFN cells not run.

* **Identical to this record:** phase 1 (0.00011 %/min; 30 signals within 0.0165 %; 20 of 23, the
  same three signals out; the response table), phase 2 (task B at ×1, ×0.5 and ×2; task A; the ten
  redraws 32.7 % mean, 5.2 to 43.6, 2 of 10), phase 3 (every table), phase 4, phase 5a, phase 5b,
  phase 6.
* **Phase 3b: the frozen sensor is identical** (0.0111 against 0.0183, 39.1095 %, 31.72 to 49.09,
  S1 7 of 10, S2 10 of 10, the 50 gains one by one, 49 of 50 above zero and 38 of 50 at 30 % or
  more). Differences elsewhere: the Gaussian process on 23 signals, retrained, lowest redraw 20.2
  there against 19.8 here (mean 39.80 against 39.76); the pre-trained sensors, which rest on
  gradient boosting, by about two points (test, with bias update −29.4 % there, −27.5 % here;
  development −43.4 against −45.7; without any sample −141.8 against −138.1). Library versions
  differ between the two machines. Every verdict unchanged.
