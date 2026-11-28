# Project 8 — Methanol from the atom to the reactor

Project 5 read the catalyst from above: 64 open experiments on Cu/ZnO/Al₂O₃ in a gradientless
reactor gave the rate as it was measured and the kinetic fingerprint of this catalyst. This
project comes from below: do kinetic models built from atomic-scale calculations reproduce
that fingerprint and those rates, and what does a 2026 universal atomic model add or lose?

The reactor is gradientless, so nothing has to be assumed about the reactor: the measured rate
is F_CH3OH / m_cat and the gas analysed is the gas the catalyst sees.
Nothing here claims a new catalyst or a new mechanism.

## 1. Research map (numbers copied from the sources, 2026-11-16)

| Source | What it gives | Published numbers |
|---|---|---|
| Graaf, Stamhuis, Beenackers, Chem. Eng. Sci. 43 (1988) 3185 | Classical fitted rate law, three reactions, two sites | k(CO₂→MeOH) 1.09·10⁵ exp(−87,500/RT); k(RWGS) 9.64·10¹¹ exp(−152,900/RT); k(CO→MeOH) 4.89·10⁷ exp(−113,000/RT); K_CO 2.16·10⁻⁵ exp(46,800/RT); K_CO2 7.05·10⁻⁷ exp(61,700/RT); K_H2O/√K_H2 6.37·10⁻⁹ exp(84,000/RT); measured at 15–50 bar, 210–245 °C |
| Vanden Bussche and Froment, J. Catal. 161 (1996) 1 | Classical fitted rate law, methanol from CO₂ only | k₁ 1.07 exp(36,696/RT); k₂ 1.22·10¹⁰ exp(−94,765/RT); K₁ 3453.38; K₂ 0.499 exp(17,197/RT); K₃ 6.62·10⁻¹¹ exp(124,119/RT) |
| Grabow and Mavrikakis, ACS Catal. 1 (2011) 365 | First full DFT-based microkinetic model, Cu(111), PW91 | parameters from DFT, then fitted to rate data on a commercial catalyst; CO₂ hydrogenation gives about 2/3 of the methanol |
| van Rensburg et al., Catal. Lett. 145 (2015) | Microkinetics from published DFT profiles | Cu(111), Cu(211), Zn-modified Cu(211); order of activity CuZn(211) > Cu(211) ≫ Cu(111) |
| Campos et al., React. Chem. Eng. 6 (2021) 868, open access | DFT-based microkinetic model for the industrial catalyst: 25 reversible steps, 3 site types, Zn coverage from the gas | one catalyst-level quantity fitted (2.00 mol/kg) plus an RWGS correction of 15.44 kJ/mol; validated on 690 points (139 from a gradientless reactor): mean error CO 8.0 %, CO₂ 3.3 %, methanol 21.7 %; 58 % of methanol points within ±20 % |
| Correction to the above, React. Chem. Eng. 6 (2021) 1483 | A mistyped Gibbs energy in the Zn-coverage routine; the authors replace the computed Zn coverage by constants chosen from the feed | Zn coverage 0.90 (no CO₂ in feed), 0.50 (CO₂/COₓ 0.001–0.90), 0.10 (above 0.90); revised mean errors CO 8.3 %, CO₂ 3.2 %, methanol 21.3 % |
| Slotboom et al., Chem. Eng. J. (2020) | Critical comparison of five steady-state laws | new physically consistent model, 10 parameters reduced to 6 |
| Project 5 (this repository) | The truth used here | 105 settled periods, 48 away from the reference point, 219–260 °C, 30–50 bar |
| Project 7, phase 3 (this repository) | The atomic engine | UMA-S-1.2.1 within 0.07 eV (H) and 0.10 eV (OH) of DFT on alloy surfaces, r = 0.93 |

## 2. Benchmark and numeric targets

* Quantity: methanol rate at activity 1 (measured rate divided by the measured activity) on the
  48 settled periods away from the reference point, 27 experiments, three catalyst charges.
* Calibration allowed to every model: one number per charge, taken at that charge's reference
  point only. Nothing else is fitted.
* Fingerprint: the regression of project 5 (ln rate against 1000/T and ln p of CO, CO₂, H₂ with
  the equilibrium term) applied to the measurements and, at the same conditions, to each model.
* Targets come from phase 1 below (the bar set by the classical laws) and from the published
  accuracy of the DFT-based model (methanol within ±20 % for 58 % of points).
* Not reopened: the external test set of project 5, which was closed there.

## 3. Programme and decision rules

**Phase 1 — the bar (done 2026-11-16, CPU).** Classical laws with their published parameters,
no fitting; null rule; a power law fitted on this catalyst with one experiment left out, as
the level that fitting can reach. No pass/fail: this phase fixes the numbers the next ones are
judged against.

**Phase 2 — the DFT-based microkinetic model (CPU).** Re-implement Campos et al. from the open
paper with its published parameters; solve the surface at each of the 105 conditions; score as
in phase 1. Rules, written before the model exists here:
* M1 it must beat the null rule (median error below 51 %).
* M2 "useful": median error ≤ 20 %. "As good as a fitted classical law": ≤ 10 %.
* M3 fingerprint: apparent activation energy within 20 kJ/mol of 97.5; orders of H₂ and CO
  within 0.3 of the measured ones; CO₂ order within 0.3 of zero.
* The absolute level (before calibration) is reported, not judged: the paper's site quantity
  was fitted to another catalyst.
* A re-implementation check comes first: the paper's own reported behaviour must be reproduced
  before any number is read.

**Phase 3 — what the atoms control (CPU).** Rules written 2026-11-16, after phase 2 fixed the
model and before any phase 3 run:
* S1, reported, not judged: degree of rate control of the 25 transition states and of the
  adsorbed intermediates, and what each does to the level, the calibrated error and the H₂ order.
* S2, atomic errors: every transition state and every adsorbed intermediate receives an
  independent random error, gas-phase thermodynamics untouched, 400 draws per size, sizes 0.02,
  0.05, 0.085 and 0.15 eV (0.085 eV is the mean of the two errors measured for UMA in project 7,
  0.072 and 0.102 eV). Reported: the 90 % interval of the level. Judged: the shape "survives" a
  size if at least 80 % of draws beat the null rule (calibrated median below 51 %) and the
  median draw stays at or below 30 %. The largest size that survives is the accuracy needed.
* S3, one structural number from the reactor: the Zn coverage is chosen on the training
  experiments only, one experiment left out at a time, grid 0.05–0.95; every other number stays
  published. Declared before the run: the idea comes from a sensitivity run on these same data in
  phase 2 (0.90 gave 5.3 %), so this is a test with a known prior. "As good as a fitted
  classical law" at ≤ 10 %. It counts as better than the 1988 law only if a paired bootstrap
  over experiments puts the 95 % interval of the difference in absolute error below zero.

**Phase 4 — the 2026 atomic model supplies the zinc effect (GPU; rule written 2026-11-16 before
any run).** `copper.py`.
Why this quantity. The published table cannot be compared with a new calculation energy by
energy: another functional (BEEF-vdW there, RPBE-trained model here), zero-point and temperature
terms folded into the numbers, adjustments for thermodynamic consistency. The difference between
site (b) and site (a) for the same species cancels most of that, needs no gas-phase energy, and
is the structural quantity phase 2 and 3 found to govern the result.
* Benchmark: the seven species the model carries on both sites. Zinc effect implied by Table 2
  (eV, site b minus site a): CO +0.70, H₂CO +0.06, H₃CO −0.21, HCOO −0.13, HCOOH +0.18,
  H₂COOH −0.15, COOH +0.01. Simple rule to beat, "zinc does nothing": mean absolute error 0.205 eV.
* Surfaces: Cu(211), 3×3 cell, 36 atoms, lower half fixed, lattice constant from the model
  itself. Zinc: the step row fully replaced (primary, Zn3) and one atom of three (secondary, Zn1).
  The source papers describe a Zn-decorated Cu(211) step; the Zn count per cell is assumed here.
* Engine: UMA-S-1.2.1, task oc20 (primary), task oc25 (secondary, reported).
* Placement: every distinct site within 2.8 Å of the step row, several orientations, loose then
  tight relaxation. A minimum counts if the bonds of the adsorbate are unchanged, it is bound,
  the slab has not rebuilt, and the binding atom sits within 2.8 Å of the step row (of a Zn atom
  on the decorated slabs).
* **B1, engine:** at least five species with a valid pair; mean absolute error ≤ 0.15 eV and
  below "zinc does nothing" on the same species. Rank correlation reported, not judged (seven points).
* **B2, reactor:** the site-(b) species of the model are moved by (computed − published) zinc
  effect; transition states and all else stay published. Passes if the calibrated median error
  on the 48 periods is ≤ 30 % and below the null rule (51.4 %), the shape line of S2. Level,
  fingerprint and the distance to the published 22.7 % are reported.
* Stated beforehand: CO₂ (physisorbed) and HCO (site a only) are outside the benchmark; no
  zero-point energies; barriers untouched (transition-state searches come only if B1 passes); the
  published values are inputs of a fitted model, not raw DFT; phase 3 found the reactor result
  very sensitive to formate on Cu/Zn (−17.6 points of median error per +10 kJ/mol), so B2 can
  move in either direction.

**Phase 4 result (2026-11-16, UMA-S-1.2.1; run time about 6 minutes per task on a T4).**
Lattice constant of Cu from the model: 3.669 Å (oc20), 3.574 Å (oc25); experiment 3.610.

Zinc effect (eV, decorated step minus copper step):

| Species | published | oc20, Zn3 (primary) | oc20, Zn1 | oc25, Zn3 | oc25, Zn1 |
|---|---|---|---|---|---|
| CO | +0.697 | +0.416 | none | +0.624 | none |
| H₂CO | +0.057 | none | −0.006 | +0.043 | −0.024 |
| H₃CO | −0.214 | −0.157 | −0.089 | −0.040 | −0.086 |
| HCOO | −0.130 | −0.039 | −0.058 | −0.008 | −0.044 |
| HCOOH | +0.184 | none | none | none | none |
| H₂COOH | −0.146 | −0.133 | −0.095 | +0.068 | +0.076 |
| COOH | +0.007 | +0.142 | −0.037 | +0.184 | −0.021 |
| valid species | | 5 | 5 | 6 | 5 |
| mean absolute error | | 0.115 | 0.071 | 0.129 | 0.109 |
| "zinc does nothing", same species | | 0.239 | 0.111 | 0.209 | 0.111 |
| rank correlation | | 1.00 | 0.90 | 0.71 | 0.30 |

"none": no minimum that kept the adsorbate intact, bound and at the step. Formic acid found none
on any decorated slab; it is weakly bound and the binding test rejects it.

**B1 met** for the primary case: five species, 0.115 eV against the limit 0.15 and against 0.239.
Five is the minimum the rule allows.

Reactor, site-(b) species moved to the computed zinc effect:

| Case | median error | mean | worst | within ±20 % | level | Eₐ | order CO / CO₂ / H₂ |
|---|---|---|---|---|---|---|---|
| Published model | 22.7 % | 18.2 % | 30 % | 48 % | 0.50 | 89.5 | 0.28 / −0.10 / 1.03 |
| **oc20, Zn3 (primary)** | **11.1 %** | 18.8 % | 92 % | 65 % | 1.72 | 57.6 | 0.14 / 0.27 / 1.08 |
| oc20, Zn1 | 7.9 % | 13.7 % | 60 % | 73 % | 1.34 | 67.9 | 0.15 / 0.17 / 1.04 |
| oc25, Zn3 | 21.2 % | 28.2 % | 168 % | 44 % | 2.46 | 41.2 | 0.13 / 0.43 / 1.15 |
| oc25, Zn1 | 9.9 % | 17.1 % | 83 % | 67 % | 1.62 | 60.6 | 0.14 / 0.24 / 1.07 |
| Measured | | | | | 1 | 97.5 | 0.18 / −0.03 / 0.64 |

**B2 met** (11.1 % ≤ 30 % and below 51.4 %). The shape survives real UMA numbers, as S2 predicted.

What this does not show:
* The whole change comes from one number. Shifts applied (kJ/mol): CO(b) −27.1, H₃CO(b) +5.5,
  HCOO(b) +8.8, H₂COOH(b) +1.2, COOH(b) +13.0. With the formate shift alone the median is 11.5 %;
  with the other four and no formate shift it is 22.6 %.
* That shift, 8.8 kJ/mol = 0.09 eV, is the size of the engine's own error (0.085 eV). In S2, 18 %
  of random draws of that size reached 11.1 % or better. The gain over 22.7 % is not established.
* The fingerprint is worse: activation energy 57.6 against 97.5 measured (published model 89.5),
  H₂ order 1.08. M3 fails on both.
* The tail is worse (worst period 92 % against 30 %), and charge 5 is worse: median by charge
  16.8 / 9.8 / 4.6 % for charges 5 / 6 / 12, against 9.1 / 23.6 / 29.0 % published.
* The four cases span 7.9 to 21.2 %: task and zinc count, both defensible, move the answer that much.
* Formic acid, a partner of the controlling step R17, is not covered.

Three results now point at the same quantity, the stability of formate on the Cu/Zn step:
its rate control (−0.49, S1), the Zn coverage the reactor prefers (S3), and this shift. In all
four cases UMA finds that zinc stabilises formate by less than the published 0.13 eV
(0.01 to 0.06 eV).

Gap after phase 4, largest first: (1) formate on the Cu/Zn step is known to about 0.1 eV and
decides the result; (2) activation energy and H₂ order; (3) formic acid and the barriers.

**Phase 4b — formate on the Cu/Zn step, pinned down (GPU, minutes; rule written 2026-11-16
before any run).** `copper.py` (second half), `micro.py` (crowding).
* Cases: steps with 3 and 4 atoms in the cell; zinc on 1, 2 or all of them; tasks oc20 and oc25.
  Zinc effect on formate as in phase 4. "Fully decorated" = all step atoms Zn: four values
  (two cell lengths, two tasks).
* Crowding: on the 4-atom step, copper and all-zinc, a second formate beside the first.
  w = [E(2) − E(1)] − [E(1) − E(0)]. It counts only if both formates stay intact and at the step.
  In the reactor model the formate becomes less stable by 2w × (its own coverage), sites (a) and
  (b) each with their own w; transition states and gas thermodynamics untouched.
* **P1, the number:** range of the four fully decorated values ≤ 0.10 eV. Reported: where the
  published −0.13 eV lies against all computed values.
* **P2, the gain:** each fully decorated value, put alone into the reactor model, gives a median
  error ≤ 17.7 % (five points under the published 22.7 %) with positive rates. Reported for each:
  mean, worst period, activation energy, orders.
* **P3, crowding:** primary task oc20, 4-atom step: computed zinc effect plus crowding on both
  sites gives a median ≤ 10 % and passes the fingerprint rule M3.
* Declared before the run: while the crowding code was being tested, its slope was scanned on the
  published model (2w = 5, 10, 20, 40 kJ/mol → median 8.6, 16.0, 35.5, 47.0 %; activation energy
  69, 48, 26, 14 kJ/mol; H₂ order 1.08 to 1.35). So it is known that a small positive w lowers
  the median and that any positive w moves the activation energy away from the measured 97.5.
  The value of w from the atomic model is not known. Two formates on four step atoms is the only
  coverage sampled; the linear law is an assumption.

**Phase 4b result (2026-11-16; 20 and 16 minutes for the two tasks on a T4).**
Zinc effect on formate, twelve values: −0.081 to +0.004 eV, mean −0.046; published −0.130.
Every value is weaker than the published one.

| | oc20, 3 atoms | oc20, 4 atoms | oc25, 3 atoms | oc25, 4 atoms |
|---|---|---|---|---|
| Zn on 1 step atom | −0.060 | −0.059 | −0.046 | −0.044 |
| Zn on 2 | −0.077 | −0.081 | −0.055 | −0.064 |
| Zn on all (fully decorated) | −0.040 | −0.030 | −0.006 | +0.004 |
| reactor, median error with that fully decorated value | 11.1 % | 13.8 % | 22.9 % | 26.6 % |
| mean / worst period | 19 / 92 % | 22 / 113 % | 30 / 178 % | 33 / 211 % |
| activation energy (measured 97.5) | 57 | 52 | 39 | 34 |
| crowding w, copper step / all-zinc step (eV) | | +0.263 / +0.151 | | +0.243 / +0.118 |

* **P1 met:** the four fully decorated values lie within 0.044 eV (limit 0.10).
* **P2 not met:** two of the four give a median above 17.7 %, and above the published 22.7 %.
  The gain seen in phase 4 does not hold across the two tasks of the same atomic model.
* **P3 not met:** with crowding the median is 47.8 %, the activation energy 12 kJ/mol, and formate
  never covers more than 36 % of the Cu/Zn sites. Neighbouring formates repel strongly in the
  atomic model (0.12 to 0.26 eV per pair); put into this mean-field model as a linear law, that
  repulsion removes the formate-covered state the measured activation energy needs.

After the verdict, a scan of the single number (zinc effect on formate, eV → median error,
activation energy, level): −0.13 → 22.6 %, 89, 0.51; −0.10 → 14.2 %, 84, 0.74; −0.08 → 8.3 %, 77,
0.97; −0.07 → 7.3 %, 73, 1.12; −0.04 → 11.1 %, 57, 1.68; −0.01 → 21.1 %, 41, 2.37; +0.01 → 28.5 %,
31, 2.82. The median stays under 17.7 % only between about −0.115 and −0.02 eV. The level and the
composition dependence are best near −0.07 to −0.08 eV, where the partly decorated steps lie; the
activation energy is best at the published value and falls steadily from there. No value of this
one number satisfies both.

Gap after phase 4b: the reactor answer moves from 11 % to 27 % when formate binding moves by
0.044 eV, the distance between two tasks of one model. Numbers from the atomic model, taken one
at a time, cannot settle this model. The open question is whether a set of energies exists that
stays inside the atomic uncertainty and fits composition and temperature together.

**Phase 5 — atoms as prior knowledge, the reactor as evidence (CPU; rule written 2026-11-16
before any run).** `hybrid.py`.
* Free: the five energies phase 3 found in control — stability of formate on Cu/Zn and on Cu,
  and the barriers R11, R15, R17. Each starts at the published value with a Gaussian prior of
  0.085 eV (the error measured for the atomic model). Nothing else moves; one calibration number
  per charge as for every model.
* Fit: least squares on ln(rate) of the training periods, measurement scatter taken as 0.06
  (the error of the power law fitted on these data), plus the prior. Tested with one experiment
  left out at a time, as the power law was.
* **H1** as good as a fitted classical law: left-out median error ≤ 10 %.
* **H2** fingerprint: the model fitted on all periods passes M3.
* **H3** consistent with the atoms: every fitted shift within 0.17 eV (two prior widths).
* **H4** better than the 1988 law: only if the paired bootstrap over experiments puts the 95 %
  interval of the difference in absolute error below zero.
* Reported: where the fitted formate shift lies against the range the atomic model computed in
  phase 4b (+4.7 to +12.9 kJ/mol relative to the published value).
* Declared: five fitted numbers against four for the power law; from earlier phases it is already
  known that formate on Cu/Zn alone can bring the median to 7 % while lowering the activation
  energy to 73 kJ/mol, so H1 is likely and H2 is the open part.

**Phase 5 result (2026-11-16).** Fit on all periods, then one experiment left out at a time.

| Energy | fitted shift (kJ/mol) | (eV) | range over the 27 left-out fits (kJ/mol) |
|---|---|---|---|
| formate on Cu/Zn, stability | +1.9 | +0.020 | +1.6 … +2.2 |
| formate on Cu, stability | −8.8 (more stable) | −0.092 | −9.2 … −5.2 |
| barrier R11 | +0.7 | +0.007 | −1.3 … +4.1 |
| barrier R15 | −0.2 | −0.002 | −0.7 … +0.1 |
| barrier R17 | −11.3 (lower) | −0.117 | −12.8 … −10.4 |

| Model | numbers from these data | median error | mean | worst | within ±20 % |
|---|---|---|---|---|---|
| Microkinetic, published | 0 | 22.7 % | 18.2 % | 30 % | 48 % |
| Graaf 1988, published | 0 | 6.6 % | 8.8 % | 29 % | 90 % |
| Power law fitted here, one experiment out | 4 | 3.9 % | 6.1 % | 23 % | 96 % |
| **Microkinetic, five energies with atomic priors, one experiment out** | 5 | **4.4 %** | 5.4 % | 28 % | 98 % |

Fingerprint of the fitted model: activation energy 101.0 (measured 97.5), orders CO 0.16 (0.18),
CO₂ −0.05 (−0.03), H₂ 0.67 (0.64). Level 1.23 of the measured rate before calibration.

* **H1 met** (4.4 % ≤ 10 %). **H2 met**: all four parts of the fingerprint, the first model in
  this project to pass M3. **H3 met**: the largest shift is 0.117 eV, 1.4 prior widths.
* **H4 met**: against the 1988 law −3.3 points of absolute error, 95 % interval [−5.3, −1.4].
  Against the power law fitted here −0.7 [−2.1, +0.6]: not distinguishable.
* The fitted formate shift on Cu/Zn (+1.9 kJ/mol) is outside the range the atomic model computed
  (+4.7 to +12.9). The data do not ask for the change phase 4 made; they ask for a lower R17
  barrier and a more stable formate on plain copper. The R17 change is the one phase 3
  extrapolated from the H₂ order (about −16 kJ/mol; fitted −11.3).

Checks added after seeing this result, rules written before running them:
* **H5, another laboratory:** the authors' own 45 fixed-bed runs, simulated with the five fitted
  shifts. With the site quantity re-fitted (one number, as allowed for every model here) the
  mean methanol error must stay within 5 points of the 11.5 % of the published energies
  (≤ 16.5 %). The result with the site quantity untouched is reported too.
* **H6, another charge:** fitted without charge 6 and tested on it, and the same for charge 5;
  median ≤ 10 % on each.

Results of the two checks:

| Check | Result |
|---|---|
| H5, the authors' 45 fixed-bed runs, site quantity untouched (2.00 mol/kg) | methanol mean error 69 %, model 1.66 × measured |
| H5, site quantity re-fitted (0.8 mol/kg, grid of 0.1) | methanol 13.6 %, 80 % within ±20 %, model 0.95 × measured; CO 2.4 %, CO₂ 8.7 % |
| same runs, published energies, 2.00 mol/kg | methanol 11.5 %, 87 % within ±20 %; CO 1.2 %, CO₂ 2.7 % |
| H6, fitted without charge 6 (13 periods), tested on its 35 periods | median 8.5 %, mean 9.2 %, worst 19 % (published model on that charge 23.6 %) |
| H6, fitted without charge 5 (36 periods), tested on its 12 periods | median 7.2 %, mean 7.6 %, worst 28 % (published model 9.1 %) |

**H5 met** (13.6 % ≤ 16.5 %): the fitted energies keep the model within two points of the
published one on another laboratory's catalyst and reactor type, once the site quantity is
re-fitted; CO₂ at the outlet is described worse than before (8.7 % against 2.7 %).
**H6 met** for both charges.

Limits: five numbers fitted to 48 periods of one laboratory; H5 and H6 were added after the main
result was seen (their rules before their runs); the fitted shifts are effective values of a
mean-field model and can compensate for what the model leaves out, so they are not a measurement
of the true energies; the atomic model (phase 4) did not predict them. The catalyst here needs
about twice the site quantity of the authors' catalyst (level 1.23 at 2.00 mol/kg here, best fit
0.8 mol/kg there), in line with phase 1.

Gap after phase 5: none against the fitted classical laws on these data (4.4 % against 3.9 % and
6.6 %). What is left is confirmation: the external test set of project 5, which has not been
opened in this project, and an atomic calculation of the R17 barrier and of formate on copper to
see whether the two fitted shifts (−0.117 and −0.092 eV) have the sign the atomic model gives.

**External test — correction and protocol (2026-11-16, written before any new data are read;
approved by the user).**
Correction of a statement made earlier in this file and to the user: the external benchmark of
project 5 is the split of this same dataset used by the paper that published it, and it was run
there once. Its test experiments are inside the table used in every phase here: 17 of the 48
evaluation periods and 7 reference periods come from them. No part of this dataset is unseen by
the model of phase 5, so no blind test exists on it.
The blind test that does exist is on the other laboratory: the fixed-bed runs of the authors of
the microkinetic model from row 46 of their Table S1 onward. Rows 1–45 were used in H5 and to set
the site quantity.
* Frozen: the five shifts of phase 5, site quantity 0.8 mol/kg, all else published (zinc coverage
  and RWGS shift chosen by the feed as in the published correction).
* Reference on the same rows: the published energies with the published 2.00 mol/kg.
* Rows are copied from the supplement by a text tool; a row is kept only if its carbon balance
  closes within 5 %, (CO + CO₂ + CH₃OH)out / (1 + 2 CH₃OH,out) against (CO + CO₂)in. Rows 1–45
  all close within 5 % under the same test. Dropped rows are counted.
* **E1, transfers:** mean error of outlet methanol of the frozen model no more than 5 points above
  the reference on the same rows. Reported separately for feeds with CO₂/COₓ up to 0.65, 0.65 to
  0.90 and above 0.90: the reactor data behind the fit contain almost only the first kind.
* Nothing is changed after this run.

**External test — outcome (2026-11-16, one run).** `external.py`. 314 rows copied (with the 45
used before, the 359 of the table); 5 dropped by the carbon-balance filter; 309 scored; none
failed to simulate.

| Mean error of outlet methanol | rows | published energies, 2.00 mol/kg | frozen model of phase 5, 0.8 mol/kg |
|---|---|---|---|
| All rows | 309 | 16.0 % (70 % within ±20 %) | 20.7 % (65 %) |
| CO and CO₂ in the feed, CO₂/COₓ up to 0.65 | 236 | 13.1 % (79 %) | 12.9 % (79 %) |
| CO₂/COₓ 0.65 to 0.90 | 38 | 27.5 % (32 %) | 24.8 % (39 %) |
| No CO₂ in the feed | 35 | 22.9 % (49 %) | 69.1 % (0 %), model 0.30 × measured |

**E1 met by its letter, narrowly:** 4.8 points above the reference, limit 5.
What the sectors say, which the single number hides:
* In the kind of gas the fit saw (CO with CO₂), the frozen model does on the other laboratory's
  catalyst as well as the published one, not better.
* With no CO₂ in the feed it fails. There methanol comes from CO on plain copper; the fit left
  that route's barrier alone and made the CO₂ route faster, and the lower site quantity that
  compensates for it (0.8 against 2.00) cuts the CO route by the same factor. The reactor data
  of this project contain no period without CO₂, so nothing in the fit could see this.
* The fitted energies are therefore effective values for syngas with CO₂, not corrected atomic
  energies. The statement of phase 5 stands inside that range and must not be made outside it.
Nothing is changed after this run.

**Phase 6 — what ages: the number of sites or their kind? (CPU; asked by the user; rule written
2026-11-16 before any run).** `aging.py`.
The catalyst loses most of its activity in every charge (charge 6: from 1.00 to 0.14 between
July and December 2024). Project 5 and every phase here divide the rate by one activity number,
measured at the reference point. That is exact only if ageing removes sites and leaves the
remaining ones as they were. If ageing changes the kind of site (zinc moving over copper, the two
site types lost at different speeds), the response to gas composition changes with age and one
number is not enough. The two cases call for different actions in a plant, so the question is:
does the rate away from the reference point, after division by the activity, still depend on
the activity?
* **G1, without any model:** operating conditions repeated at different ages (same charge,
  temperature within 3 °C, pressure within 5 bar, feed CO₂/COₓ within 0.05, H₂ within 2 bar; at
  least 4 periods and an activity range of at least 0.15). In each group, slope of
  ln(rate / activity) against activity, with the group mean removed; one pooled slope, 95 %
  interval from resampling experiments. Pure loss of sites predicts zero.
* **G2, with the model:** the frozen model of phase 5 with the share of Cu/Zn sites allowed to
  drift with age, share = 0.50 + k (1 − activity), k chosen on the training experiments (grid
  −0.6 … +0.6), one experiment left out; against k = 0 on the same periods, paired bootstrap over
  experiments. Reported: the chosen k and its range over the folds.
* Statements allowed. "The kind of site changes with age": G1 interval excludes zero **and** G2
  improves the error with its interval below zero. "The response changes with age but the zinc
  picture does not describe it": G1 only. "No change of kind detectable": neither; then the
  size of change these data could have detected is stated from the G1 interval.
* Declared: three charges, conditions not randomised over age (later experiments differ from
  earlier ones), activity itself comes from the reference runs of project 5; a change of kind
  that leaves the response at these conditions unchanged cannot be seen.

**Phase 6 result (2026-11-16).** Two repeated conditions qualify, both in charge 6: 14 periods
in 10 experiments. Inside each group the temperature varies by 0.2–0.3 °C and is not correlated
with age (−0.05), so the slopes are not a temperature artefact.

| Repeated condition | periods | activity range | rate ÷ activity, youngest → oldest (mol/h/kg) | slope |
|---|---|---|---|---|
| 228.3 °C, 50 bar, CO 5.4, CO₂ 2.35 bar | 10 | 0.63 → 0.46 | 29.2 → 31.2 | −0.44 |
| 249.5 °C, 50 bar, CO 10.4, CO₂ 1.55 bar | 4 | 0.99 → 0.40 | 73.8, 76.5, 94.2, 117.6 | −0.79 |

* **G1: the interval excludes zero** (pooled slope −0.75, 95 % interval −0.82 to −0.40). After
  division by the activity the rate still rises as the catalyst ages. At 249.5 °C the catalyst
  that the activity number rates at 0.40 delivers 0.64 of its fresh rate (117.6 × 0.397 against
  73.8 × 0.986): the activity measured at the 229 °C reference overstates the loss at 250 °C.
* **G2: no gain.** A drifting share of Cu/Zn sites is chosen at −0.1 to 0 and changes the error by
  +0.07 points (interval −0.03 to +0.18).
* Verdict by the rule: **the response changes with age, but the zinc picture does not describe it.**
  Ageing here is not a plain loss of identical sites.

**G3, written after G1 and G2 were seen and before it is run.** If ageing changes the response,
a correction learned on the 14 repeated periods must help on the 34 evaluation periods that were
not used for it. Correction of the rate ÷ activity: factor exp[(1 − a)(γ_T x_T + γ_C x_C)], with
x_T = 1000/T_ref − 1000/T and x_C = ln(p_CO₂/p_CO) − the same at the reference point of the charge;
γ_T and γ_C solved from the two group slopes (two numbers from two slopes, no freedom left).
Applied to the frozen model of phase 5 and, as a cross-check, to the 1988 law. **G3 met** if the
mean absolute error on the 34 other periods falls, paired bootstrap over experiments, 95 %
interval below zero, for the frozen model. Declared: both groups are in charge 6; the 34 other
periods include charges 5 and 12; two groups cannot separate temperature from composition
beyond these two directions.

**G3 result, and what the residuals show (2026-11-16).**
* **G3 not met.** γ_T = 9.2 (77 kJ/mol of extra activation energy per unit of activity lost),
  γ_C = 0.37. On the 34 other periods (21 experiments) the mean error of the frozen model goes
  from 5.4 % to 44.5 % with the correction (difference +39 points, interval +19 to +62); for the
  1988 law from 9.0 % to 51.9 %. The effect seen in the two repeated conditions is not a general
  law of ageing.
* Looked at afterwards, residual of the frozen model (measured against predicted):
  - all 48 periods, charge mean removed: no relation to activity (slope −0.05, correlation −0.13;
    the 34 other periods +0.06, +0.15);
  - first repeated condition (228.3 °C): residuals between −3 % and +3 % with no trend. Its raw
    slope came from one experiment run at a lower CO pressure (4.9 against 5.5 bar). The grouping
    rule of G1 did not bound the CO pressure; that was an error in its design;
  - second repeated condition (249.5 °C): −11.5 %, −12.2 % for the two youngest experiments
    (activity 0.99 and 0.92, the first days of charge 6), −1.9 % at 0.63, +15.4 % at 0.40;
  - the other hot periods of aged catalyst (activity 0.14 to 0.44, 255 to 260 °C): +0.8 to +7.1 %.
* Reading, stated as a reading: between activity 0.9 and 0.14 one activity number describes the
  ageing to within the 5 % error of the model, so in this range the data are compatible with a
  loss of sites of one kind. The deviation is confined to the first days of a fresh charge at
  250 °C, two experiments: too few to tell a real run-in of the catalyst from a timing effect
  (the activity is taken from the reference run, the hot period runs hours apart, and a fresh
  catalyst loses activity fastest).
* By the letter of the rule the verdict was "the response changes with age"; with G3 and the
  residuals that sentence is not supported beyond the fresh catalyst and is withdrawn as a
  general statement.

**Phase 7 — virtual catalysts: a learner whose prior is the atomic model (CPU; asked by the user,
who wants a method of our own in place of tested ones; rule written 2026-11-17 before any run).**
`virtual.py`.
Why the tabular foundation model failed here: its prior is generic tables. The same principle
with a prior made for this problem: every draw of the 45 atomic energies inside their uncertainty
(0.085 eV), with a zinc share and a site quantity, is one virtual catalyst with its own kinetics.
The learner is the posterior over virtual catalysts given the measurements it is shown; with few
measurements it leans on the atoms, with many on the data. All 45 energies and the zinc share are
free (phase 5 freed five), and the result is a distribution, so every prediction carries a range.
Where a method can still gain: inside the training envelope the fitted laws sit at 4 %, and the
scatter of repeated periods is computed first to see how much room is left; outside the envelope
the present sensor fails (349 % in project 5) and the frozen model of phase 5 fails without CO₂.
* Stage A, our reactor: posterior from the 48 evaluation periods (Gaussian around the best fit).
* **V1, inside the envelope:** one experiment left out. Reported against 4.4 % (phase 5) and
  3.9 % (power law), with the scatter of repeats (same experiment, same condition) as the floor.
  "Better than phase 5" only if the paired bootstrap interval is below zero.
* **V2, our reactor outside the envelope:** the four settled periods with a single carbon source
  (three CO₂ only, one CO only; charge 5, never used in this project), predicted from the
  in-envelope posterior with nothing fitted on them. Four points: descriptive. Counted as a gain
  only if the error is below 50 % on at least three and below the power law's on all four.
* **V3, a new catalyst from a few runs (the other laboratory, 354 runs):** k = 3, 5, 10 runs
  shown, drawn at random 20 times, the rest predicted. Three learners with the same runs:
  (a) published energies, site quantity from the shown runs; (b) frozen model of phase 5, site
  quantity from the shown runs; (c) virtual catalysts: energies from our reactor's posterior,
  zinc share and site quantity inferred from the shown runs. **Met** if at k = 5 learner (c) is at
  least 2 points below (a) over all runs and not more than 5 points above it in any feed sector.
  Reference line: the authors' own model fitted on all their runs, 16.0 % on the 309.
* Details fixed before the runs (2026-11-17, after stage A's fit and before V1, V2, V3):
  V1 refits all 45 energies and the zinc share from zero in every fold (no warm start from the
  full fit, which would leak the held-out experiment). V2 needs a zinc share for a feed the
  posterior never saw: **primary** = the published rule for that feed (0.10 with CO₂ only, 0.90
  with CO only), **secondary** = the share fitted inside the envelope kept unchanged; both are
  reported, and the count in the rule uses the primary. V2 comparators: the power law fitted on all
  105 periods, Graaf 1988, the published energies, the frozen model of phase 5, each scaled by the
  charge's reference point only. V3 members: published energies, phase 5, the best fit of stage
  A, and 32 posterior draws; zinc share on a grid (0.10, 0.30, 0.50, 0.70, 0.90), one value per
  feed sector with a prior centred on the published value (sd 0.2), so a sector with no shown
  run falls back to the published value; site quantity on a grid 0.25–2.5 mol/kg. The prediction
  is the posterior median; the 90 % range is scored by how often the measurement falls inside.
* Declared: 309 of these runs were seen once in the external test, so V3 compares learners under
  equal information and is not blind; fixed-bed outlets are integrated with a fast fixed-step
  scheme checked against the accurate one; measurement scatter assumed 0.06 (ours) and 0.10
  (theirs) in ln units.

**Phase 7b — what the atomic prior buys in data: learning curve on the other laboratory (CPU;
rule written 2026-11-17 after V1–V3 and before any run of this phase).**
Why: V3 showed no gain at 3–10 shown runs, and a diagnostic on the same simulations (all runs
used, best zinc share per feed range) put every set of energies at about 15 %: the mechanistic
structure itself stops there on that reactor. Whatever is left is model error that only data can
correct, so the question becomes how many runs a new catalyst needs.
* Learners, same shown runs, k = 5, 10, 20, 50, 100, 200, drawn at random 20 times:
  (a) published energies + site quantity; (c) virtual catalysts (phase 7);
  (d) **virtual catalysts + a Gaussian process on what they leave** (inputs: 1000/T, ln p,
  ln flow, the three feed fractions; target: ln measured − ln predicted on the shown runs);
  (e) the same Gaussian process alone on ln outlet (no chemistry);
  (g) gradient boosting alone (second data-only reference).
* **D1 (data efficiency) met** if (d) is at least 2 points below both (a) and the better of
  (e)/(g) at every k from 10 to 50. Reported in any case: the runs each learner needs to reach
  10 %, and where the data-only learner overtakes.
* **D2 (which runs to do)**: the k runs chosen by the virtual catalysts themselves, greedily where
  they disagree most (prior spread of ln outlet over energies, zinc share and site quantity; no
  measurement used), against the 20 random choices, learner (d). Met if the designed choice is at
  least 2 points below the random mean at k = 5 and k = 10.
* Declared: all 354 runs have been looked at before (external test, V3, the diagnostic), so
  nothing here is blind; hidden runs are scored only by learners that did not see them.

* **D3 (outside the shown region), rule added 2026-11-17 after D1/D2 and before its run:** random
  draws inside one laboratory's grid are interpolation, the easy case for a data-only learner. Four
  regions are hidden in turn and everything else is shown: feeds without CO₂ (35 runs), CO₂-rich
  feeds (38), the highest temperature (260 °C), the highest pressure (61 bar). Met if learner
  (d) is below both the Gaussian process alone and the published energies in at least 3 of 4.

**Phase 7 and 7b — results (2026-11-17).**
Stage A (all 45 energies + zinc share fitted on the 48 evaluation periods, 159 s): in-sample
3.7 % median; largest moves R17 −0.144 eV, H on site c −0.081, R15 −0.068, R21 −0.061, formate on
Cu −0.061; zinc share 0.44 but hardly identified (posterior 0.07–0.93).
* **V1 not better.** One experiment out, refit from zero: 4.8 % median, 5.3 % mean, worst 28 %
  (phase 5: 4.4 / 5.4; power law 3.9 / 6.1). Paired mean difference vs phase 5 −0.12
  [−0.63, +0.35], vs power law −0.82 [−2.01, +0.36]: both intervals contain zero. Scatter of
  repeated periods (same experiment, same condition): 7 pairs, median 3.5 %, so the three
  learners sit within about one point of what the measurements allow. (The session restarted
  during this run; 26 of 27 folds were recovered from the log at 0.1 % precision, the last refit.)
* **V2 not met by the primary rule; the secondary variant passes its bar.** Signed error on the
  four single-carbon periods (CO₂ only, CO only, CO₂ only, CO₂ only):
  virtual catalysts with the published zinc rule −88, −26, −88, −89 %; with the envelope zinc
  share −33, −9, −31, −39 %; power law −87, +341, −88, −91 %; Graaf −20, +277, −18, −27 %;
  published energies −87, −28, −86, −88 %. Diagnostic afterwards: phase 5's five energies with
  zinc 0.5 everywhere give −37, −14, −35, −42 %, so the gain comes from dropping the published
  switch of zinc coverage by feed, not from freeing 45 energies. The 90 % range of the
  secondary variant misses the three CO₂-only periods (top of range 20, measured 26–29 mol/h/kg).
* **V3 not met.** At 5 shown runs: virtual catalysts 17.1 % against 17.7 % for the published
  energies (−0.65 points, 2 needed), and 6 points worse without CO₂ (31.5 vs 25.1). Coverage of
  the 90 % range: 0.76–0.80 against 0.55–0.60. **My error, corrected before this verdict:** the
  first run gave every feed above 0.65 the published zinc share of 0.10, which the publication
  uses only above 0.90; that penalised the published learner (CO₂-rich 54 % in place of 28 %) and
  made the rule look met (−3.7 points). One of 32 posterior draws was dropped: its surface never
  reaches a steady state, so the reactor integration does not end (`micro.py` now stops such a
  surface after 30 s and `virtual.py` gives that virtual catalyst up; published numbers unchanged).
* Diagnostic with all 354 runs seen and the best zinc share per feed range: published energies
  14.9 %, phase 5 15.2 %, best fit of our reactor 14.8 %. The mechanistic structure stops near
  15 % on that reactor whatever the energies or the zinc share.
* **7b, D1 not met as written (tie at 10 runs), large gain from 20 runs.** Mean error on hidden runs:

  | shown runs | published | virtual | virtual + GP | GP alone | boosting alone |
  |---|---|---|---|---|---|
  | 5 | 17.7 | 17.8 | 18.3 | 88.9 | 82.6 |
  | 10 | 17.5 | 17.5 | 17.4 | 71.4 | 61.4 |
  | 20 | 17.4 | 15.1 | 11.3 | 53.9 | 39.4 |
  | 50 | 17.6 | 13.9 | 6.1 | 20.4 | 22.3 |
  | 100 | 17.4 | 13.5 | 4.4 | 6.3 | 12.9 |
  | 200 | 17.5 | 13.2 | 2.9 | 3.8 | 10.8 |

  Runs needed for 10 %: virtual + GP 25, GP alone 83, the others never within 200. Virtual + GP
  is below GP alone in all 20 draws at every size (difference at 100 runs −1.9 ± 1.2, at 200
  −0.9 ± 0.4). The published energies do not improve with more runs.
* **D2 not met.** Runs chosen where the virtual catalysts disagree: 15.6 % at 5 runs against
  18.3 % for random (−2.7), but 19.5 % against 17.4 % at 10.
* **D3 not met (2 of 4).** Hidden region, virtual + GP / GP alone / published: 260 °C 3.6 / 7.1 /
  13.6; 61 bar 15.5 / 79.8 / 20.3; CO₂-rich feeds 28.8 / 11.7 / 27.5; feeds without CO₂ 71.1 /
  451.8 / 24.9. The combination extends in temperature and pressure and fails on a feed class it
  has not been shown.
* Reading: inside the envelope of our reactor nothing separates the learners beyond the scatter
  of the measurements. On the other reactor the published mechanism is the limit (15–17 %) and a
  learner on top of the virtual catalysts removes it with a quarter to a third of the runs a
  data-only learner needs. Not blind: these runs were seen in the external test.

**Phase 7 rerun by the user (Colab, 2026-11-17).** The whole notebook, end to end. V1 identical
(4.8 / 5.3 / 28). Learning curve, ours / his: 20 runs 11.3 / 11.2, 50 runs 6.1 / 6.2, 100 runs
4.4 / 4.3, 200 runs 2.9 / 2.9; hidden regions 71.1 / 73.3, 28.8 / 31.0, 3.6 / 3.5, 15.5 / 16.1.
Two differences. His run kept 26 of 32 draws against 31 here, because the give-up was a time
limit (30 s) and his machine is slower: **my defect**; the limit is now a count of solver steps
(500 000; a normal surface needs 5 000–40 000), the same on any machine. And the designed
choice of runs (D2) gave 35.5 % at 5 runs in his run against 15.6 % here: it depends on which
draws are kept, so it is unstable as well as not met.

**Phase 7c — blind test on a third laboratory (rule written 2026-11-17 before any simulation of
these runs; they have been checked for balances only).**
Data: Slotboom et al., Chem. Eng. J. 389 (2020) 124181; data set DOI 10.17632/fxwg9nbz2z.1,
CC BY 4.0. 94 fixed-bed runs on an industrial Cu/ZnO/Al₂O₃ catalyst, **feed CO₂ + H₂ only**
(CO 0.005 %), 178–260 °C, 20–50 bar, two tubes (0.81–1.54 g). Declared: the original repository
is not reachable from here; the file comes from a public GitHub mirror
(shekharsameer2308/exi1, `data/processed/methanol_kinetics_clean.csv`, labelled "published
Slotboom et al.") and has not been compared with the original; balances close (sums 100,
carbon out/in 0.98–1.01). The published mechanism may have been tuned with these runs (its
authors validated on literature data); our learners have never seen them. This is the feed
class that no learner was shown in phase 7b and that the other laboratory does not contain.
* Frozen from phase 7b, nothing retuned: the same virtual catalysts (energies from our reactor),
  the same zinc prior (class "CO₂ only": centred on the published 0.10, sd 0.2), the same grid of
  site quantity, the same Gaussian process and boosting settings, scatter 0.10. Two forced
  adaptations: the bed mass of each run is its own (π/4·d²·L·density), and the feature "ln flow"
  becomes "ln(flow / bed mass)" because there are two tubes; the CO fraction is constant and is
  dropped. Flow taken at its stated temperature and 1 bar.
* Shown runs k = 5, 10, 20, 50, drawn at random 20 times; error on the hidden runs.
* **B1 met** if at k = 20 and at k = 50 "virtual catalysts + GP" is at least 2 points below both
  the published energies and the better data-only learner. Scored once.
* **B2 (zinc share with CO₂ only):** our reactor said the published switch to 0.10 hurts (V2).
  Confirmed in a third laboratory if, with all 94 runs shown, the posterior puts more than half
  of its weight on a zinc share of 0.30 or more; contradicted if more than half stays on 0.10.
* **B3 (new idea, written before its run): the surface as coordinate.** Same learner as
  "virtual catalysts + GP", but the Gaussian process reads the state of the surface in place of
  the operating conditions: ln coverage of formate on both sites, CO, methoxy, H, OH and the free
  sites of the three site types at the predicted outlet, from one fixed switch-free model
  (published energies, zinc share 0.5, no feed-dependent barrier, 2.00 mol/kg), plus 1000/T.
  Tested twice: (i) here, same draws: met if it is at least 1 point below the conditions version
  at k = 20 and 50; (ii) in the other laboratory with a whole region hidden (as D3): met if it is
  below the conditions version in at least 3 of the 4 regions.

**Phase 7c — results (2026-11-17, scored once).** 94 runs, 32 of 35 members integrate (the
frozen phase-5 set is one of the three given up; it is not used by any learner here). The
published model exactly as published (2.00 mol/kg, zinc 0.10), nothing shown: 35.9 %.
Mean error on the hidden runs:

| shown runs | published | virtual | virtual + GP | on the surface | GP alone | boosting alone |
|---|---|---|---|---|---|---|
| 5 | 32.7 | 34.1 | 25.7 | 22.1 | 34.5 | 33.5 |
| 10 | 32.6 | 29.8 | 16.3 | 14.7 | 20.4 | 25.2 |
| 20 | 32.5 | 29.2 | 10.3 | 12.2 | 11.5 | 18.9 |
| 50 | 33.6 | 29.6 | 5.9 | 9.6 | 6.3 | 10.4 |

* **B1 not met.** Against the published energies the gain is 22 points at 20 runs and 28 at 50
  (better in all 20 draws). Against the Gaussian process alone it is 1.2 points at 20 runs and
  0.3 at 50, below the 2 required; the advantage is at 5 runs (8.8 points, better in 13 of 20
  draws) and 10 runs (4.1, 15 of 20). Runs to reach 10 %: about 21 against about 26, far from the
  25 against 83 of the other laboratory. The atoms alone stay near 30 % here.
* **B2 undecided (verdict withdrawn).** Here the posterior kept 0.75 on a zinc share of 0.10; the
  user's rerun, with the same code and draws that differ only by rounding in the fit, gave 0.93
  on 0.30. Cause, checked here: with all 94 runs shown the weight sits on one or two virtual
  catalysts (effective number 1.6); the first prefers 0.10, the second 0.30; without the first the
  posterior is 1.00 on 0.30, without the first two 1.00 on 0.10; the best log-likelihoods are
  −460.5 (0.10) and −461.8 (0.30) against −513 (0.50). The test separates low from high zinc
  share and nothing finer. **My error:** I reported "contradicted" from a single set of draws.
  Any question of the kind "which value does the model choose" is from now on repeated over
  resampled sets of virtual catalysts before it is reported.
* **B3 not met, both parts.** Surface as coordinate against conditions: (i) here −3.6 and −1.7
  points at 5 and 10 runs, +2.0 and +3.7 at 20 and 50; (ii) other laboratory, hidden regions:
  feeds without CO₂ 98.7 against 71.1, CO₂-rich 21.3 against 28.8, 260 °C 5.4 against 3.6,
  61 bar 7.6 against 15.5: better in 2 of 4. It helps when little is shown and when pressure
  or feed moves, and loses once 20 runs are shown.
* **My error during scoring:** the first scoring dropped the given-up members by position, which
  shifted the best fit out of the virtual set. Rescored with members kept in place; the table is
  the same to 0.1 point (the best fit carries almost no weight here). Also corrected before any
  scoring: the first simulation job was stopped and restarted twice for speed (each bed now starts
  from the previous bed's inlet surface, 12 times faster, outputs equal within 1.3e-4).
* Reading: on a laboratory never seen, with a feed class never shown, the combination brings the
  error from 33 % (published mechanism) to 10 % with 20 runs and 6 % with 50, is never behind
  the data-only learner, and is ahead of it only below 20 runs. The large data saving measured
  in the other laboratory does not carry over to this simpler one-feed data set.
* These 94 runs have now been seen; any further tuning on them is no longer blind.

**Phase 7c rerun by the user (Colab, 2026-11-17).** 31 virtual catalysts kept, as here (the
count-based give-up works). Ours 26.2 / 16.3 / 10.3 / 5.9 (here 25.7 / 16.3 / 10.3 / 5.9); GP alone
and published identical; on the surface 22.1 / 15.2 / 12.4 / 9.7 (here 22.1 / 14.7 / 12.2 / 9.6).
Only the zinc posterior differs (see B2).

**Phase 7d — one learner, two languages (rule written 2026-11-17 before any run; not blind: both
other laboratories have been seen).**
The Gaussian process on operating conditions wins from 20 runs and in temperature; the one on
the surface state wins below 20 runs, in pressure and on CO₂-rich feeds. One learner in place of
a choice between two: the residual is modelled as a sum of two functions, one of the conditions
and one of the surface state, each with its own amplitude and length scales, all set by the
marginal likelihood of the shown runs only. Second change, from the D3 analysis: for a feed class
with no shown run the zinc share is the published one (the wide prior made the atoms alone give
99 % on feeds without CO₂ where the published value gives 25 %).
* Learners: conditions (7b), surface (7c), **combined**, each with and without the second change;
  GP alone and published as before. Same draws of shown runs as 7b and 7c.
* **C1 (never loses):** combined within 0.5 point of the better of the two single-language
  versions at every size in both laboratories (10 sizes).
* **C2 (hidden regions, other laboratory):** combined within 1 point of the better of the two in
  at least 3 of 4 regions.
* **C3 (the fallback):** with the second change, feeds-without-CO₂ hidden goes below 30 %, and the
  curve of the other laboratory at 5 and 10 runs improves by at least 1 point.
* Reported, not a rule (the third laboratory is no longer blind): combined against GP alone at
  20 and 50 runs there.

**Phase 7d — results (2026-11-17).** No rule met; the combined learner is a small step, not a
change of level.

| shown runs | other lab: conditions | surface | combined | third lab: conditions | surface | combined |
|---|---|---|---|---|---|---|
| 5 | 18.3 | 17.4 | 18.0 | 25.7 | 22.1 | 22.5 |
| 10 | 17.4 | 15.8 | 16.1 | 16.3 | 14.7 | 14.9 |
| 20 | 11.3 | 10.8 | 10.4 | 10.3 | 12.2 | 10.5 |
| 50 | 6.1 | 6.3 | 6.0 | 5.9 | 9.6 | 6.5 |
| 100 | 4.4 | 4.2 | 3.9 | | | |
| 200 | 2.9 | 3.4 | 2.8 | | | |

* **C1 not met by 0.06 point.** Combined minus the better single language: other laboratory
  +0.56, +0.24, −0.47, −0.17, −0.34, −0.10; third laboratory +0.43, +0.23, +0.22, +0.52. Within
  0.5 at 8 of 10 sizes, ahead of both at 4.
* **C2 not met (2 of 4).** Hidden region, conditions / surface / combined: CO₂-rich 28.8 / 21.3 /
  **13.0**; 260 °C 3.6 / 5.4 / **2.8**; 61 bar 15.5 / **7.6** / 15.1; without CO₂ **71.1** / 98.7 /
  91.6 (published 24.9, GP alone 11.7 on CO₂-rich).
* **C3 not met, and my diagnosis was wrong.** Using the published zinc share for an unseen class
  changes nothing on feeds without CO₂ (atoms 98.7 before and after) and moves the curve by
  +0.2 and −0.5 point at 5 and 10 runs. The failure is not the prior on zinc: the virtual
  catalysts that fit mixed feeds equally well disagree on a feed without CO₂, because nothing shown
  constrains the energies of the CO route.
* Combined against GP alone in the third laboratory (not blind any more): −12.0, −5.5, −1.0,
  +0.2 points at 5, 10, 20, 50 runs.
* Where phase 7 stands: against the published mechanism the gain is large in both laboratories
  (17.5 → 6 and 33 → 6 with 50 runs); against a data-only learner it is large in the wide
  feed space of the other laboratory up to 50 runs and limited to fewer than 20 runs in the
  one-feed third laboratory; it extends in temperature; a feed class never shown stays out of
  reach, and three attempts at it (surface language, combination, fallback) did not close it.

**Phase 8 — virtual catalysts from several laboratories, one laboratory left out (rule written
2026-11-17 before any fit; not blind: all three data sets have been seen).** `pooled.py`.
So far the energies of the virtual catalysts come from our reactor alone (48 periods, one feed
type), and "atoms alone" stops at 13–18 % in the other laboratory and near 30 % in the third.
Question: does the atomic part get better when it is fitted on two laboratories and tested on
the one it has not seen? If yes, every added data set improves the prior, which is the property a
shared model of a catalyst family needs.
* One fit per left-out laboratory: the 45 energies shared; per laboratory its own site quantity
  and zinc share(s) (ours: one zinc share and the calibration per charge, as before). Scatter
  0.06 (ours) and 0.10 (fixed beds), prior 0.085 eV on every energy. To keep the fit affordable
  the fixed beds enter by a fixed subset (every 6th run of the other laboratory, every 2nd of
  the third), chosen by position, not by result.
* Then exactly the protocol of 7b / 7c on the left-out laboratory, same draws of shown runs, same
  frozen learner (conditions); only the origin of the energies changes (best fit + 24 draws).
* **P1 (the atoms improve):** "atoms alone" at 10 shown runs at least 3 points better than with
  the energies of our reactor only, in both fixed-bed laboratories.
* **P2 (the method improves):** "atoms + GP" at least 1 point better at 10 and at 20 shown runs,
  in both.
* **P3 (our reactor from the two others, nothing of ours in the fit):** published zinc share,
  one calibration number per charge as for every law in this project. Met if the median error on
  the 48 periods is below 10 % (published energies 22.7 %, Graaf 6.6 %, phase 5 fitted here 4.4 %).
* Reported in any case: the moved energies in each fit, and whether the three fits agree on them
  (sign and size of the five largest), which is the test that the corrections are chemistry and
  not a patch per laboratory.

**Phase 8 — results (2026-11-17).** Three fits of 8 iterations each (cost 3138 → 261 without our
reactor, 1635 → 140 without the third laboratory, 2935 → 400 without the other one); 22 and 23
of 25 pooled virtual catalysts integrate in the left-out fixed beds.

| left out | learner | energies from | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---|---|---|---|---|---|---|---|
| third lab | atoms alone | our reactor | 34.1 | 29.8 | 29.2 | 29.6 | | |
| third lab | atoms alone | ours + other lab | 29.9 | 25.7 | 23.0 | 23.9 | | |
| third lab | atoms + GP | our reactor | 25.7 | 16.3 | 10.3 | 5.9 | | |
| third lab | atoms + GP | ours + other lab | 23.8 | 14.4 | 10.2 | 5.2 | | |
| other lab | atoms alone | our reactor | 17.8 | 17.5 | 15.1 | 13.9 | 13.5 | 13.2 |
| other lab | atoms alone | ours + third lab | 19.5 | 16.6 | 13.2 | 13.7 | 12.9 | 12.7 |
| other lab | atoms + GP | our reactor | 18.3 | 17.4 | 11.3 | 6.1 | 4.4 | 2.9 |
| other lab | atoms + GP | ours + third lab | 19.8 | 16.5 | 9.2 | 6.6 | 4.1 | 2.9 |

* **P1 not met.** Atoms alone at 10 runs: −4.1 points in the third laboratory (better in 17 of
  20 draws), −1.0 in the other (11 of 20); 3 were required in both.
* **P2 not met.** Atoms + GP: third laboratory −2.0 at 10 runs and −0.1 at 20; other laboratory
  −0.8 at 10 and −2.1 at 20; 1 point was required at both sizes in both.
* **P3 met on the median only.** Our reactor from the two other laboratories, nothing of ours in
  the fit: median 9.5 % (published energies 22.7 %), but mean 18.4 %, 58 % of periods within
  ±20 %, charge 5 at 23.7 % against 7.7 % for charge 6, and a wrong fingerprint (Ea 64 kJ/mol
  against 97.5 measured, H₂ order 1.07 against 0.64). Graaf's law does 6.6 % here.
* **The fits do not agree on the chemistry.** Correlation of the 45 moves between fits: 0.48,
  0.12, 0.12 (and −0.19 to 0.26 with the fit on our reactor alone). Signs flip for methoxy on
  Cu/Zn (−0.24, +0.02, +0.05 eV) and formate on Cu (+0.23, +0.02, −0.04). Two moves have the same
  sign and size in all three: CO on Cu more stable by 0.12–0.16 eV and OH by 0.10–0.17 eV; neither
  appears when our reactor is fitted alone. Several moves are 2–3 times the 0.085 eV margin.
* Reading: a second laboratory improves the atomic part a little and unevenly (4–6 points where
  it was worst, 1–2 or nothing where it was already at 13–18 %). The corrections are mostly a
  patch per data set, which points at the structure of the mechanism (constant zinc share by
  feed class, three site types, no coverage effects) more than at its energies. The limit of
  "atoms alone" (about 13 % and 23 %) is not removed by more data of the same kind.

**Phase 9 — a change of structure: zinc coverage as a function of the gas (asked by the user after
phase 8; rule written 2026-11-17 before any fit; not blind).** `zinc.py`.
The published mechanism holds the zinc coverage of the copper surface constant along the reactor
and switches it between three values by the feed (0.90 without CO₂, 0.50, 0.10 with CO₂ only).
Phases 7–8 let each laboratory and feed class have its own value and the energies still had to
patch each data set. Chemistry says the coverage follows how reducing the gas is at that point
of the bed (ZnO + CO ⇌ Zn + CO₂, ZnO + H₂ ⇌ Zn + H₂O), so it should move along the reactor as
CO, CO₂ and water change.
* New structure: zinc share = 0.05 + 0.90·σ(a₀ + a₁·ln(p_CO/p_CO₂) + a₂·ln(p_H₂/p_H₂O) + a₃·(1/T)),
  evaluated with the local gas at every point of the bed (a floor of 0.001 bar under each pressure);
  **one function for all laboratories**, four numbers learnt with the 45 energies. A laboratory
  keeps only its site quantity. The feed-dependent barrier of the published model is left as it
  is, so that zinc is the only change. Same data subsets, scatter and prior as phase 8.
* **Z1 (unseen laboratory):** one laboratory left out, then the few-shot protocol; here the left-out
  laboratory can adjust its site quantity only. "Atoms alone" at 10 shown runs at least 3 points
  below phase 8 (third laboratory 25.7 %, other laboratory 16.6 %), in both.
* **Z2 (unseen feed class, the standing gap):** fit on our reactor, the third laboratory and the
  mixed feeds of the other laboratory; no gas without CO₂ anywhere in the fit. Predict the 35 runs
  without CO₂ of the other laboratory (site quantity from the fit). Met below 30 % (published
  24.9 %, fitted on those runs; ours so far 71–99 %).
* **Z3 (our reactor, single carbon source):** the four periods of V2 from the same fit, which has
  not seen them. Met if the error is below 50 % on at least three (V2's bar).
* Reported: the four numbers of the function and what zinc share they give at inlet and outlet
  of typical runs; our reactor from the two other laboratories; cost of the fits against phase 8.
* Declared: with a₁ > 0 the function goes to high zinc coverage without CO₂ by construction of
  its first input; whether the size is right is what Z2 tests.

**Phase 9 — results (2026-11-17).** Four fits of 10 iterations (none fully converged: the cost was
still falling by 1–10 % per iteration). With a = 0 the code reproduces a constant zinc share of
0.5 to 1.5e-6.
* **Z1 not met.** One laboratory left out, "atoms alone" at 10 shown runs: third laboratory 25.6 %
  against 25.7 % in phase 8; other laboratory 19.3 % against 16.6 % (worse in 13 of 20 draws, and
  worse at every size by 2–4 points). With the learner on top: third laboratory 13.8 against 14.4
  at 10 runs and 9.7 against 10.2 at 20; other laboratory 17.9 against 16.5 and 12.4 against 9.2.
  In phase 8 the left-out laboratory could adjust its own zinc share; here only its site quantity.
* **Z2 not met, badly.** The 35 runs without CO₂, from the fit that saw no such gas: 197 %,
  all over-predicted (published 24.9 %, ours before 71–99 %).
* **Z3 met, and stable across fits.** The four single-carbon periods of our reactor (CO₂ only,
  CO only, CO₂ only, CO₂ only), signed error: rule's fit +9, +47, +14, +1 %; fit without the third
  laboratory −23, −40, −20, −29; without the other laboratory +17, −9, +22, +9; **without our own
  reactor** −12, +21, −9, −20. Every period below 50 % in every fit. Control with the phase-8
  energies fitted on our reactor and the third laboratory but zinc constants: −41, −71, −39, −46
  (our zinc share) and −76, −81, −75, −78 (the third laboratory's): pooling alone does not do it,
  the function does. Before this phase: −33, −9, −31, −39 at best, −88 with the published rule.
* **The fit to the laboratories it is given improves a lot:** final cost against phase 8, same
  data, same prior: 129.9 against 260.5 (other + third), 131.7 against 400.2 (ours + third),
  125.5 against 140.1 (ours + other; first written as 148.5, the cost two iterations before the end: my transcription error, found in the comparison of 2026-11-19), with fewer zinc parameters.
* **The shape of the function is not identified.** a₁ (CO/CO₂): −1.65, −0.50, −1.25, −0.02;
  a₂ (H₂/H₂O): +2.75, +0.13, +0.47, +2.05. Stable: zinc share falls as water builds up along
  the bed (4 of 4), and does not rise with CO/CO₂ (3 clearly negative, 1 zero), which is the
  opposite of the published switch and the reason for Z2: runs without CO₂ need a high share and
  the function gives 0.06–0.27 there. Zinc share for the CO-only period of our reactor: 0.15,
  0.21, 0.06, 0.90 depending on the fit.
* Our reactor from the two other laboratories: median 11.9 % (phase 8: 9.5), mean 16.9 (18.4),
  65 % within ±20 % (58), Ea 83 kJ/mol (64; measured 97.5), H₂ order 1.32 (1.07; measured 0.64).
  Energy moves still up to 0.18–0.29 eV; agreement between fits 0.63, 0.16, 0.01.
* Reading: letting the zinc share follow the gas along the bed is supported by the data it is
  fitted on and repairs our reactor outside its envelope, robustly. It does not make an unseen
  laboratory easier, and a feed with no CO₂ at all is a different regime that a four-number
  monotonic function cannot reach from mixed and CO₂-only gas. What the function mostly supplies
  is an inhibition by water that the mechanism lacks.

**Phase 10 — water blocking in the mechanism, and a zinc level per catalyst (rule written
2026-11-17 before any fit; not blind).** `water.py`.
Phase 9 left two leads. (1) The zinc function mostly supplies an inhibition by water. If that is
site blocking, it belongs in the mechanism: a share 1/(1 + K·p_H₂O/√p_H₂) of the Cu/Zn sites stays
free (OH from water holding the site), K = exp(w₀ + w₁·(1/T)), two numbers; the copper sites are
untouched, which is what separates blocking from a change of zinc coverage. (2) An unseen
laboratory could adjust its site quantity only, and did no better than with zinc constants.
Catalysts differ in zinc content, so the shape of the function is kept shared and its **level**
(an offset on a₀) becomes a property of the catalyst, learnt from the shown runs with the site
quantity.
* Fits restart from the phase-9 solutions, 6 more iterations, for three sets (ours + third;
  ours + other; ours + third + mixed feeds of the other). Two variants under identical
  conditions: **S1c** = phase 9 continued (no water term), **S2** = with the water term. The
  comparison is S2 against S1c, never against phase 9 itself, so that extra iterations are not
  credited to the water term.
* The neural-network version of the zinc function announced after phase 9 is postponed: four
  numbers were already not identified; it will be tried only if the shape proves to be the limit.
* **W1 (is the water term real?):** met if in at least 2 of the 3 fits the cost of S2 is more
  than 5 % below S1c and the water weight a₂ of the zinc function falls below half of its S1c
  value. Otherwise the two descriptions cannot be told apart with these data, and it is said so.
* **W2 (unseen laboratory, level per catalyst):** primary learner = S2 with level and site
  quantity inferred from the shown runs (best fit + 12 draws; level on a grid −2…+2, prior
  sd 1.5). "Atoms alone" at 10 shown runs at least 3 points below phase 8 in both laboratories
  (25.7 % and 16.6 %). Controls reported: S1c with level, and both variants with site quantity only.
* **W3 (nothing broken):** the four single-carbon periods of our reactor stay below 50 % in all
  three fits of S2.
* Reported: runs without CO₂ of the other laboratory from the fit that saw none (expected to
  fail: nothing in the function or the term can know that regime), and their error inside the
  few-shot protocol when some of them happen to be shown.

**Phase 10 — results (2026-11-17).** No rule met. With the water term switched off the code
reproduces phase 9 to 1e-7.
* **W1 not met: the water term adds nothing.** Final cost, S1c / S2: 127.11 / 127.10 (ours +
  third), 125.04 / 125.09 (ours + other), 189.9 / 195.4 (ours + third + mixed). Its weight barely
  leaves the start (w₀ −4.05, −3.79, −2.18) and a₂ does not fall (0.17 → 0.26, 0.33 → 0.43,
  2.07 → 2.31). **Correction to phase 9:** I wrote that the zinc function "mostly supplies an
  inhibition by water that the mechanism lacks". After 6 more iterations a₂ is small in two of
  three fits (0.17, 0.33, 2.07) and an explicit blocking term is not used by the data. The sign
  is stable; the reading as a missing water inhibition is not supported.
* **W2 not met.** "Atoms alone" at 10 shown runs, S2 with a level per catalyst: third laboratory
  27.6 % (phase 8: 25.7), other laboratory 15.7 % (16.6). What the test did show: with the level
  shared, the other laboratory goes to 41 % (phase 9, four iterations earlier: 19 %); with a level
  per catalyst it returns to 14–16 %. The level of the zinc response is a property of each
  catalyst, and a function with a per-catalyst level does as well as zinc constants per catalyst,
  not better. The 19 % → 41 % move with more iterations also says these fits are ill-conditioned.
* **W3 not met by one value.** Single-carbon periods of our reactor, S2: +20, −21, +26, +12
  (ours + third); −21, −39, −18, −28 (ours + other); +14, **+54**, +20, +7 (with mixed). The three
  CO₂-only periods stay within 7–28 % in every fit and variant; the CO-only period moves between
  −39 % and +57 %.
* Runs without CO₂ from the fit that saw none: 235–242 %. Inside the few-shot protocol, when some
  of them are among the shown runs (learner on top, level per catalyst): 37 % at 5–10 shown, 21 %
  at 20, 14 % at 50, 10 % at 100, 6 % at 200; the published model fitted on all of them: 24.9 %.
* **In the terms of project 5 (activity read from the running data):** its 10 single-carbon
  periods (6 CO₂ only, 4 CO only; 4 settled). Median error of the activity: fitted power law
  199 % (project 5's own sensor: 349 %); zinc-function model 16 %, 39 %, 32 % in the three fits
  (CO₂ only 16, 30, 14; CO only 19, 49, 39). Inside the envelope the sensor reads to about 3 %.
* Reading: the structural line has given one robust result (the catalyst outside the feed
  envelope of our reactor: from hundreds of percent to 15–40 %) and no gain for an unseen
  laboratory, where a per-catalyst level only recovers what zinc constants already gave. A
  richer function (the postponed neural network) is not indicated: the limit is the level per
  catalyst and the conditioning of the fits, not the shape.

**Phase 11 — does the catalyst remember the gas? (asked by the user after phase 10; rule written
2026-11-17 before any relation is computed.)** `memory.py`.
Phases 9–10 treated the surface as following the gas instantly. Project 5 left facts that an
instant surface cannot produce: activity at the reference point rose by more than 2 % in 11 of
54 transitions between experiments (once +28 % in less than a day) and 15 transitions stay
unexplained by more than 10 %. A surface that follows the gas slowly (zinc moving on and off the
copper over hours) would do both: the rate keeps drifting after a change of gas, and a control
run taken before the surface has settled reads an activity that is not the settled one.
This uses what only this data set has: 398 h of time-resolved operation with many switches.
* Declared: while checking the structure of the table I saw its first 14 rows (experiments 019 to
  023); in 019–020 the rate drifts down after a switch to CO₂-rich gas and up after the switch
  back. The rule is written after that glimpse; the test is on all pairs.
* Quantity: **late drift** of each period = slope of ln(outlet methanol) against time from 25
  minutes after the period starts to its end (%/h), at least 15 minutes of data. The gas volume
  is renewed every 2–3 minutes, so after 25 minutes mixing is over and what still moves is the
  catalyst (or the temperature, controlled for below).
* Pairs: consecutive periods of one experiment, at most 60 minutes apart. **Composition-only
  switches**: temperature within 1 K, pressure within 0.3 bar, flow within 3 %.
* **M1 (direction, reversible):** among composition-only switches that change ln(p_CO/p_CO₂) by
  at least 0.5, the late drift has the sign of that change in at least 75 % of pairs (chance: 50 %).
* **M2 (size, and not an artefact of settling):** over all composition-only switches, the rank
  correlation between late drift and the change of ln(p_CO/p_CO₂) is at least 0.5, and stays at
  least 0.3 after removing what the change of methanol level between the two periods explains
  (what a slow instrument or mixing would produce).
* **M3 (the jumps of project 5):** over the 54 transitions, the jump ln(a_next/a_last) has a rank
  correlation of at least 0.4 with the late drift of the last control run before it; and of the
  11 rises above 2 %, at least 7 follow a control run that was still rising by 1 %/h or more.
* **M4 (one relaxation model, experiments left out):** state s relaxes to ln(p_CO/p_CO₂) of the
  current gas with one time constant τ; ln rate = settled value + G·(s − its settled value). τ
  and G fitted on the late drifts of all periods of the composition-only chains; met if with
  whole experiments left out it explains at least 30 % of the variance of the late drift.
* **M5 (use):** correcting each last control run for its unfinished relaxation with that model
  lowers the median error of "hold the last control run" over the 54 transitions by at least
  1 point (project 5: 5.8 %) and leaves at most 6 rises above 2 %.
* If M1 and M2 fail the idea is dropped and said so.

**Phase 11 — results (2026-11-17, scored once).** Late drift measured on 139 of 159 periods,
median standard error 0.16 %/h. 80 consecutive pairs, 32 composition-only, 25 of them with a
late drift.
* **M1 met.** 20 composition-only switches change ln(p_CO/p_CO₂) by 0.5 or more; the late drift
  has the sign of the change in 16 (80 %, p = 0.006).
* **M2 not met.** Rank correlation over the 25 pairs 0.17 (0.5 required); 0.51 once the change of
  methanol level is removed. The level alone correlates 0.51 with the drift.
* **M3 not met.** Jump between experiments against the late drift of the last control run: 0.35
  (p = 0.01; 0.4 required). 9 of the 11 rises follow a control run still rising by 1 %/h or
  more, but so do 25 of the 43 other transitions, and the two largest rises (+25 %, +24 %)
  follow control runs that were nearly flat (+2.0, +0.6 %/h).
* **M4 not met.** One relaxation to ln(p_CO/p_CO₂): with experiments left out R² = −1.36, rank
  correlation −0.40, time constant at the edge of its range. **M5 not met:** nothing changes
  (median hold error 5.6 % before and after, 11 rises before and after).
* Follow-up looks, made after the scoring and declared as such:
  - **CO + CO₂ on both sides (15 pairs):** all 10 large switches have the sign of the change
    (p = 0.001), rank correlation 0.81, about 2.2 %/h per unit of ln(CO/CO₂): towards CO the rate
    climbs, towards CO₂ it sinks, and it reverses when the feed is switched back.
  - **A single-carbon feed involved (10 pairs):** 9 fall whatever the direction; CO only −30 %/h
    (median), CO₂ only −5.6 %/h. This is what breaks M2 and M4.
  - **It is slow, and it is the catalyst:** in the periods of two hours or more the drift is
    −8.4 / −2.3 / −1.1 %/h (experiment 024, 25–60 / 60–120 / after 120 min), +16.6 / +5.4 / +3.5 on
    the way back, −10.7 / −3.3 / −1.4 and −6.7 / −2.4 / −1.2 in two others. A sampling line would
    be flat long before two hours; at least two time scales, tens of minutes and hours.
  - **Control runs are taken on a rising curve:** 44 of 68 rise by 1 %/h or more, median +2.3 %/h.
* Reading: the catalyst does remember the gas, clearly and reversibly in CO + CO₂ feeds; a
  single relaxation towards the CO/CO₂ ratio is the wrong law (two time scales, and a different
  behaviour without one of the carbon oxides), and the jumps between experiments are not
  explained by it (0.35). Consequence for everything before: periods of 60–80 minutes are
  still moving by 2–5 %/h, so part of the 3.5 % scatter between repeats that every model of our
  reactor runs into is this memory, not measurement noise.

**Phase 12 — a memory model with two time scales, and the settled value of every period (rule
written 2026-11-17 before any fit of it).** `memory2.py`.
Phase 11 showed the memory and showed that one relaxation is the wrong law. Here the whole curve
of each period is used, in the CO + CO₂ experiments only (experiments containing a single-carbon
period are left out of the fit and receive no correction).
* Model, five numbers for the whole data set: two states (fast, slow), each relaxing with its own
  time constant towards ln(p_CO/p_CO₂) of the gas in the reactor; the rate is its settled value
  times exp(G₁·(fast − settled) + G₂·(slow − settled)); at the start of every experiment both
  states sit at one common stand-by value. No freedom per experiment or per period except the
  settled level of the period, which is what we are after. Fitted by making every curve flat
  after correction (points later than 25 minutes into the period).
* Honest scoring: experiments in 8 groups; each group is corrected with numbers fitted on the
  other seven.
* **N1 (it flattens what it has not seen):** the median absolute late drift of the periods, after
  correction, is at most half of what it is before.
* **N2 (repeats):** the 7 pairs of repeated periods (same experiment, same condition), compared
  by their settled values: median difference at least 1 point below the 3.5 % of phase 7.
* **N3 (the floor of the models of our reactor):** the power law, one experiment left out, on
  settled rates in place of period means (activity taken from the settled control runs of the
  same experiment): median error at least 0.5 point below 3.9 %, mean not above 6.1 %.
* Reported: the two time constants, how far from settled the periods were (the size of the
  correction), and the same for Graaf's law (6.6 %).
* Declared limits: the settled value of each state is assumed to depend on the CO/CO₂ ratio
  only (not on temperature or pressure); the gas during the gap between two periods is taken as
  the gas of the next one; activities are corrected with the mean correction of the control runs
  of their experiment, an approximation of project 5's interpolation.

**Phase 12 — results (2026-11-17).** On synthetic curves made by the model itself the fit
recovers the five numbers (0.36 h, 5.06 h, 0.029, 0.049, 0.99 for 0.35, 5.0, 0.03, 0.05, 1.0).
On the real curves (59 CO + CO₂ experiments, 139 periods, 120 with a late drift):
* **N1 not met.** Median absolute late drift 2.30 → 1.82 %/h (1.15 required); 52 % of periods
  get flatter.
* **N2 met** on 7 pairs: median difference between repeats 3.5 → 2.1 %; 6 of 7 pairs closer, one
  much worse (1.1 → 6.0).
* **N3 not met, the opposite:** power law, one experiment left out: 3.91 → 6.14 % median, 6.14 →
  7.56 % mean. Graaf 6.63 → 6.00 % median, 8.78 → 8.97 % mean.
* **Cause, a flaw of my design:** the slow time constant runs to its bound (100 h) in the full fit
  and in 4 of the 8 folds (0.9–1.8 h in the others), with a gain that changes sign (−0.38 to
  +0.05). A state slower than a period is constant inside the period, so "make every curve
  flat" cannot see it; it then acts as a free factor depending on the CO/CO₂ ratio and distorts
  the settled values (corrections down to −26 %). The fast part is stable: 0.2–0.9 h, gain
  0.05–0.09 per unit of ln(CO/CO₂), stand-by state 1.0–1.4.
* **Phase 12b, rule added before its run:** same tests N1–N3, two variants that the objective can
  identify: one state only; two states with the slow one bounded at 10 h. Declared as a second
  attempt after the failure above.

**Phase 12b — results.** One state: stable over the 8 folds (time constant 0.55–1.16 h, 0.65 h
on all data; gain 0.058–0.079, 0.068 per unit of ln(CO/CO₂); stand-by state 1.24, the catalyst
comes back from idle as if it had seen CO/CO₂ ≈ 3.5). Two states bounded at 10 h: the slow one
sits on its bound in 4 folds and its gain changes sign again; not identified.
* **N1 not met** (one state): 2.30 → 1.83 %/h, 54 % of periods flatter. The part slower than a
  period is still there and cannot be measured this way.
* **N2 met:** repeats 3.5 → 1.3 % (7 pairs: 1.1, 3.5, 7.8, 4.2, 3.5, 2.8, 2.5 before; 1.1, 2.9,
  5.5, 2.1, 1.3, 0.0, 0.8 after; none worse).
* **N3 not met:** power law 3.91 → 4.13 % median (mean 6.14 → 6.07). Graaf 6.63 → 5.37 % median
  (mean 8.78 → 8.48). The correction on the 48 evaluation periods is small (median 0.05 % on the
  rate, 1.2 % on the activity): by the late part of a settled period the fast state has relaxed.
* Reading: the scatter between repeats was mostly memory; the 3.9 % of the fitted power law is
  not. Where the memory must matter is where the surface has not relaxed: the periods project 5
  flagged as unsettled.
* **S1, rule added before its run:** the activity sensor on the unsettled CO + CO₂ periods that
  carry an activity label (power law fitted on settled periods of the other experiments;
  activity read as rate / predicted fresh rate; labels unchanged). With the one-state correction
  (numbers fitted without the experiment) applied to the rate over the whole period: met if the
  median error falls by at least a quarter, with the settled periods not worse by more than
  0.3 point.

* **S1 not met.** 12 unsettled CO + CO₂ periods with a label: sensor error 8.5 → 9.4 % median
  (11.6 → 12.6 mean); better on 5 (13.4 → 1.7, 9.4 → 4.7, 4.8 → 0.8, 4.2 → 0.3), worse on 5
  (11.8 → 25.0 on the first day of the charge, 8.0 → 20.2). Settled periods 4.07 → 4.21 %.
* **Where the memory line ends.** Established: the catalyst remembers the gas (phase 11); the
  fast part is measured and stable (about 40 minutes, 7 % of rate per unit of ln(CO/CO₂)); it
  accounts for most of the scatter between repeated periods (3.5 → 1.3 %). Not obtained: a part
  slower than a period cannot be identified from these curves; correcting for the fast part
  lowers neither the error of the fitted law (3.9 → 4.1 %) nor that of the activity sensor on
  unsettled periods. The line is closed here; what would open it again is data with long holds
  after each switch (several hours), which this data set has for a handful of periods only.

**Phase 13 — a learner that has seen other reactors first (the user's idea, 2026-11-17; rule
written before any simulation or fit).** `meta.py`.
Weak spot: with 5 or 10 shown runs the learner on top of the virtual catalysts adds nothing
(other laboratory 18.3 / 17.4 % against 17.8 / 17.5 % for the atoms alone), because the settings
of its Gaussian process (how fast the model error changes with temperature, pressure, flow and
composition, and how large it is) are themselves fitted on those 5 or 10 points. Idea: learn
these settings beforehand from simulated reactors of **other reactions**, where a "true" kinetics
and an imperfect model of it are both known, so that the learner arrives knowing what the error
of a mechanistic model usually looks like.
* Simulated tasks, no methanol chemistry in them: five generic families in an isothermal fixed
  bed (reversible synthesis A + 2B ⇌ C; reversible shift A + B ⇌ C + D; consecutive A → B → C;
  hydrogenation with competitive adsorption and over-hydrogenation; three-lump cracking with
  catalyst decay, the FCC-like one). 60 tasks per family, 40 conditions each. "Truth" = kinetic
  numbers drawn at random; "imperfect model" = the same family with activation energies off by
  about 8 kJ/mol, orders by 0.15, adsorption constants by a factor exp(0.7), and in 30 % of tasks
  the inhibition term missing; its overall scale is calibrated, as a site quantity is. These
  sizes are choices made now, before any result.
* What is learnt: six numbers (length scale for temperature, pressure, flow and one shared by the
  composition inputs; amplitude; noise) maximising the likelihood of all simulated tasks together.
* Test, same draws of shown runs as before, same virtual catalysts, both laboratories, k = 5, 10,
  20, 50. Learners on the residual of the virtual catalysts: **fitted** (as in 7b, the reference);
  **pre-trained** (the six numbers fixed, nothing fitted on the shown runs); **pre-trained then
  adapted** (the six numbers start from the pre-trained values and move with the shown runs, held
  by a prior of one log-unit); control: settings taken from the real residuals of the *other*
  laboratory.
* **T1 (the idea):** "pre-trained" at least 1 point below "fitted" at 5 and at 10 shown runs, in
  both laboratories.
* **T2 (usable at every size):** "pre-trained then adapted" at least 1 point below "fitted" at 5
  and 10 runs and not more than 0.5 point above it at 20 and 50, in both laboratories.
* Reported: the six numbers learnt from each family left out in turn (are they a property of
  mechanistic models in general or of one family?), and the control.

**Phase 13 — results (2026-11-17).** 300 simulated reactors of five non-methanol families, 93 s
in all. On tasks drawn from a known Gaussian process the pre-training recovers the settings.
Mean error on the hidden runs, learner on the residual of the virtual catalysts:

| laboratory | learner | 5 | 10 | 20 | 50 |
|---|---|---|---|---|---|
| third | fitted on the shown runs (7c) | 25.7 | 16.3 | 10.3 | 5.9 |
| third | **pre-trained** | 18.6 | 11.9 | 7.9 | 5.6 |
| third | pre-trained then adapted | 19.1 | 13.6 | 9.9 | 6.0 |
| third | settings of the other laboratory | 23.7 | 17.9 | 15.2 | 7.9 |
| other | fitted on the shown runs (7b) | 18.3 | 17.4 | 11.3 | 6.1 |
| other | **pre-trained** | 17.7 | 16.4 | 10.7 | 7.5 |
| other | pre-trained then adapted | 17.8 | 17.0 | 10.2 | 6.2 |
| other | settings of the third laboratory | 17.2 | 15.7 | 10.5 | 7.2 |

* **T1 not met as written, by the other laboratory at 5 runs.** Pre-trained minus fitted: third
  laboratory −7.1, −4.4, −2.3, −0.4 (better in 17, 17, 15, 11 of 20 draws); other laboratory
  −0.6, −1.0, −0.6, +1.4. One point was required at 5 and at 10 runs in both.
* **T2 not met, same reason.** Pre-trained then adapted minus fitted: third laboratory −6.6,
  −2.7, −0.4, 0.0; other laboratory −0.5, −0.4, −1.2, +0.1. It is never behind the fitted
  learner by more than 0.1 point at any size, in either laboratory.
* **The settings are a property of mechanistic-model error in general, not of one family:**
  leaving each family out in turn gives length scales of 1.9–2.4 (temperature), 3.4–5.2
  (pressure), 2.0–2.8 (flow), 4.5–5.9 (composition), amplitude 0.31–0.39. The real residuals of
  the third laboratory give 1.5, 2.8, 3.1, 5.4 and 0.46: close. Those of the other laboratory
  give 1.6, 3.5, 7.1 and **0.58** for composition: there the error of the mechanism changes
  ten times faster with the feed than in any simulated reactor, which is why pre-training helps
  it little at small sizes and costs 1.4 points at 50 runs.
* Against the data-only learner in the third laboratory (34.5 / 20.4 / 11.5 / 6.3): the
  pre-trained learner is ahead by 15.9, 8.5, 3.6 and 0.7 points; about 14 runs to reach 10 %
  against about 26. With the fitted learner the lead had vanished at 20 runs (B1).
* Not blind: both laboratories had been seen before; nothing of them or of methanol entered the
  pre-training, and the sizes of the simulated model errors were fixed before the run.
* Reading: the user's idea holds. What a learner needs to know before seeing a new catalyst is
  how the error of a mechanistic model behaves, and that can be learnt from reactors of other
  reactions. It pays where the new data set resembles those reactors (one feed type) and little
  where the feed space is wide and the error is sharp in composition.

**All phases rerun by the user (Colab, 2026-11-19), compared number by number.** Seven notebooks
(phases 11, 12, 13, 7c + 7d, 8, 9, 10), final code 2026-11-17c, his saved phase-7 files.
* **Identical:** phase 11 (16 of 20, p = 0.006; 10 of 10, 0.81; 0.35; 44 of 68) and phase 12
  (0.65 h; repeats 3.5 → 1.3; power law 3.91 → 4.13; Graaf 6.63 → 5.37; sensor 8.5 → 9.4): no fit of
  the mechanism is involved. Also identical: every row that does not use the virtual catalysts
  (published model, GP alone), the pre-training of phase 13 (300 reactors, the learnt settings),
  the fits of phase 8 on "other + third" and "ours + third" (260.5, 400.2), our reactor from the
  two others in phase 8 (9.5 / 18.4 / Ea 64), the rule's fit of phase 9 (+9, +47, +14, +1; 197 %).
* **Phases 7b, 7c, 7d, 13: within about one point, same as his rerun of 2026-11-17.** His
  notebook read his own saved phase-7 fit and simulations. Third laboratory, ours / his:
  fitted learner 25.7 / 26.2 at 5 runs, equal from 10; pre-trained 18.6, 11.9, 7.9, 5.6 /
  18.6, 12.0, 7.9, 5.6. Other laboratory: fitted 18.3, 17.4, 11.3, 6.1 / 19.0, 18.6, 11.2, 6.2;
  pre-trained 17.7, 16.4, 10.7, 7.5 / 18.2, 17.8, 11.2, 7.2; atoms alone 17.8 … 13.2 / 18.3 … 14.9
  (his other-laboratory set is the one simulated on 2026-11-17 before the give-up became a count:
  26 of 32 kept against 31 here). Largest single difference: hidden region 61 bar, two languages
  together, 15.1 / 9.2. Every verdict unchanged (B1, B3, C1–C3, T1, T2 not met; zinc posterior
  0.93 on 0.30 in his run, as on 2026-11-17: B2 stays undecided).
* **Phase 8: one fit ends elsewhere.** "Ours + other": 140.1 here, 140.6 there (the paths part at
  iteration 5). Third laboratory left out, atoms alone: 29.9, 25.7, 23.0, 23.9 / 28.5, 25.6, 25.1,
  25.9; with the learner 23.8, 14.4, 10.2, 5.2 / 23.0, 15.2, 10.1, 5.4. Kept virtual catalysts 22
  and 23 here, 24 and 25 there. Checked here on 2026-11-19: scoring again from the saved fits with
  the final code gives 22 and 23 and the recorded table to 0.1, so this record is not stale; the
  borderline members integrate on one machine and not on the other. P1 and P2 not met in both.
* **Phases 9 and 10: the fits are not reproducible between machines.** Final cost, here / there:
  "other + third" 129.9 / 177.1 (apart from iteration 2), "ours + third" 131.7 / 146.0, "ours +
  other" 125.5 / 125. Consequences: our reactor from the two others, median 11.9 / 16.8, mean
  16.9 / 20.7, Ea 83 / 66; single-carbon periods from the fit without our reactor −12, +21, −9,
  −20 / −5, +32, −2, −13; other laboratory at 10 runs 19.3 / 17.8; shared zinc level in phase 10
  41 / 51 % (per catalyst 15.7 / 16.3). Verdicts unchanged: Z1, Z2 not met, Z3 met in both runs
  (every period below 50 %), W1–W3 not met, sensor outside the envelope 16, 39, 32 / 17, 37, 32
  against 199 for the power law in both.
* Reading: what rests on the measurements alone is exact. What passes through a fit of the 45
  energies moves by about a point between machines in phases 7 and 13, by two in phase 8, and the
  zinc-function fits of phases 9 and 10 end at different points, as their conditioning said they
  would (phase 10, W2). No conclusion changes. For anything published: the fitted energies, the
  draws and the simulated beds are shipped as files and the notebooks score from them by default
  (refit as an option), and the numbers of phases 9 and 10 are quoted as ranges over the two runs.

**Phase 6 (conditional) — memory or evidence** for a language-model agent given these tools.

## 4. Limits stated before any result

Partial pressures are used as fugacities. The fingerprint regression has collinear inputs
(the experiments were not designed to separate CO, CO₂ and H₂), so orders are compared between
model and measurement under the same regression, not read as true orders. Three charges, one
of them with three periods. The reference point fixes the scale, so errors are errors of shape
in temperature and composition.

## 5. Results

**Phase 1.** 105 settled periods; 48 away from the reference point in 27 experiments.

| Model | median error | mean | worst | within ±20 % | level before calibration |
|---|---|---|---|---|---|
| Null rule: same rate as at the reference point | 51.4 % | 49.3 % | 128 % | 12 % | — |
| Graaf 1988, published parameters | 6.6 % | 8.8 % | 29 % | 90 % | 7.5 mol/h/kg at the reference point against 26–46 measured |
| Vanden Bussche–Froment 1996, published parameters | 35.2 % | 36.6 % | 93 % | 25 % | about twice the measured rate |
| Power law fitted on this catalyst, one experiment out | 3.9 % | 6.1 % | 23 % | 96 % | — |

| Fingerprint | Eₐ (kJ/mol) | order CO | order CO₂ | order H₂ |
|---|---|---|---|---|
| Measured | 97.5 | 0.18 | −0.03 | 0.64 |
| Graaf 1988 | 108.4 | 0.07 | −0.04 | 1.00 |
| Vanden Bussche–Froment 1996 | 40.1 | 0.66 | 0.33 | −0.92 |

(Project 5 reported 97, 0.18, −0.01 and 0.71 from a slightly different fit of the same form.)

* A rate law fitted in 1988 on another catalyst, with one calibration number per charge,
  predicts this data set to 6.6 % (median); fitting on the data itself reaches 3.9 %. The room
  left for any better kinetics is therefore about 3 points, and the bar for an atom-based model
  is high.
* The same law is 3.5 to 6 times too low in absolute rate: the shape of the kinetics carried
  over across 38 years of catalysts, the level did not.
* Its remaining error rises with temperature (correlation 0.62), in line with its higher
  activation energy (108 against 97.5 kJ/mol).
* The CO₂-only law of 1996 describes these CO-rich conditions poorly (35 %) and gives a
  different fingerprint.

Gap after phase 1: none yet for the atom-based model, which has not run. The numbers it meets
are 51 % (null), 6.6 % (classical, calibrated) and 3.9 % (fitted here).

**Phase 2 (2026-11-16).** `micro.py`: 25 steps, 23 surface species, the 150 numbers of Table 2,
the constant Zn coverage of the correction, the site quantity 2.00 mol/kg, the RWGS shift for
feeds above CO₂/COₓ 0.65 (two of the 105 periods). The surface is solved at the measured gas
composition of each period; nothing is fitted here.

Re-implementation checks, done before the reactor data were scored:

| Check | Result |
|---|---|
| Sums of the copied table over five global routes against the Gibbs parameters of the supplement (Table S2) | A₁ within 0.03 kJ/mol, A₂ within 0.04 J/mol/K, A₃ within 0.03 J/mol/K: the rounding of the printed table |
| Gas at equilibrium | largest net rate 2 % of the forward rate, the same rounding |
| The authors' own fixed bed, first 45 runs of their Table S1 (1.50 g, 41 bar, 210–260 °C, CO₂/COₓ 0.09–0.59) | outlet methanol: mean error 11.5 %, 87 % within ±20 %, median model/measured 0.97; CO 1.2 %, CO₂ 2.7 %. Their constant 0.50 is also the best of 0.3/0.5/0.7/0.9 in this rebuild (16.6/11.5/13.0/14.9 %) |
| Degrees of rate control | sum to 1.000; formic acid hydrogenation on Cu/Zn (R17) 0.33–0.54 and formate hydrogenation (R15) 0.12–0.21, HCO hydrogenation (R11) for the CO route; formate covers 66–99 % of the Cu/Zn sites. The paper names the same steps and the same dominant species |

Limits of the check: the 45 runs are a subset of 690 points; the flow unit of Table S1 is read
as mL/min at 298.15 K and 1 bar (with 273.15 K the mean error is 12.7 %); binary interaction
parameters of the paper's equation of state are not used (see the fugacity line below).

| Model | median error | mean | worst | within ±20 % | level before calibration |
|---|---|---|---|---|---|
| Null rule | 51.4 % | 49.3 % | 128 % | 12 % | — |
| Graaf 1988, published parameters | 6.6 % | 8.8 % | 29 % | 90 % | 0.17 of the measured rate |
| Power law fitted on this catalyst, one experiment out | 3.9 % | 6.1 % | 23 % | 96 % | — |
| **Campos 2021 microkinetic model, published parameters** | **22.7 %** | 18.2 % | 30 % | 48 % | 0.50 of the measured rate (0.48, 0.53, 0.51 for the three charges) |

| Fingerprint | Eₐ (kJ/mol) | order CO | order CO₂ | order H₂ |
|---|---|---|---|---|
| Measured | 97.5 | 0.18 | −0.03 | 0.64 |
| Graaf 1988 | 108.4 | 0.07 | −0.04 | 1.00 |
| Campos 2021 microkinetic | 89.5 | 0.28 | −0.10 | 1.03 |

Rules: **M1 passed** (22.7 % against 51.4 %). **M2 not met**: 22.7 % is above the 20 % line for
"useful" and far from the 10 % line; the fitted 1988 law is 16 points better. **M3 not met**:
activation energy (8 kJ/mol off), CO order (0.10 off) and CO₂ order pass; the H₂ order is 0.39
too high (limit 0.3). The 1988 law has the same H₂ order (1.00).

* The model does on these independent data what its authors report on their own: 18 % mean
  error here against 21 % published, 48 % of points within ±20 % against 58 %.
* Its absolute level is the closest of all: half the measured rate with a site quantity fitted
  to another catalyst, where the 1988 law gives one sixth.
* The error is one-sided: 44 of 48 predictions are low once the scale is set at the reference
  point. Sixteen of the 48 periods sit in one narrow region (about 228 °C, 50 bar, CO 4.6–6.7
  bar, CO₂ 2.2–2.4 bar). Counting each of the 27 distinct conditions once gives 19.8 % (1988 law 7.6 %,
  null 51 %, fitted power law 4.1 %): the ranking does not depend on the repeats.
* Fugacities from Peng–Robinson (no binary parameters) instead of partial pressures: 21.5 %,
  activation energy 91.2; no change of verdict.

After the verdict, not part of it (sensitivity on the same data):

| Zn coverage used for all periods | 0.10 | 0.30 | 0.50 (published) | 0.70 | 0.90 |
|---|---|---|---|---|---|
| median error | 35.9 % | 29.4 % | 22.7 % | 11.9 % | 5.3 % |
| Eₐ / order CO / order H₂ | 79 / 0.68 / 0.99 | 85 / 0.43 / 1.05 | 89 / 0.28 / 1.03 | 94 / 0.17 / 0.99 | 98 / 0.09 / 0.93 |

One structural number, the share of Cu/Zn sites, moves the result from 36 % to 5 %; the level
hardly moves (0.49–0.52). The same number on the authors' own runs is best at 0.50. This is a
hypothesis produced by looking at the test data, so it is tested under a rule in phase 3 (S3).
The H₂ order stays near 1 for every Zn coverage: that gap is in the energies, not the structure.

Gap after phase 2, largest first: (1) composition dependence, governed by the Zn coverage
(22.7 % against 6.6 %); (2) H₂ order 1.03 against 0.64; (3) level, a factor 2.

**Phase 3 (2026-11-16).** `atoms.py`; 1,600 draws, all solved.

S1, at the reference point (rate control: +1 means the rate follows that energy fully):

| Energy | rate control | H₂ order per +10 kJ/mol |
|---|---|---|
| Formate on Cu/Zn, stability (HCOO(b)) | −0.49 | −0.04 |
| HCO hydrogenation on Cu, barrier (R11) | +0.47 | −0.08 |
| Formic acid hydrogenation on Cu/Zn, barrier (R17) | +0.36 | +0.25 |
| Formate on Cu, stability (HCOO(a)) | −0.18 | +0.08 |
| Formate hydrogenation on Cu/Zn, barrier (R15) | +0.14 | −0.09 |

Five of 45 energies carry the rate; every other one is below 0.06. The H₂ order answers mainly to
one barrier, R17: about 16 kJ/mol (0.16 eV) lower would bring 1.03 to the measured 0.64 if
nothing else moved (a linear extrapolation, not a claim about that barrier).

S2, independent random errors on all 45 energies, 400 draws per size:

| Error size (eV) | level, 90 % interval (model/measured) | span | calibrated median error: median draw / worst tenth | beats the null rule | Eₐ, 90 % interval (kJ/mol) | shape survives |
|---|---|---|---|---|---|---|
| 0.02 | 0.28 – 0.94 | ×3 | 20.9 % / 30.0 % | 100 % | 78 – 98 | yes |
| 0.05 | 0.10 – 2.2 | ×22 | 22.0 % / 38.2 % | 100 % | 57 – 112 | yes |
| **0.085 (measured for UMA)** | 0.026 – 6.3 | ×240 | 25.3 % / 44.4 % | 97.8 % | 35 – 130 | yes |
| 0.15 | 0.002 – 14 | ×8,400 | 31.7 % / 52.2 % | 88.5 % | 19 – 148 | no |

* At the error measured for UMA the absolute rate is lost: a factor of about 15 either way. The
  shape after one calibration number degrades little (22.7 % published, 25.3 % median draw), and
  the rule is met. The fingerprint is not kept: only 17 % of those draws would pass M3, and the
  activation energy ranges over 95 kJ/mol.
* The largest size that survives is 0.085 eV. For the level to hold within a factor of about 2,
  errors near 0.02 eV are needed, which no present method delivers, DFT included.
* Limit: errors are drawn independently. Real errors of one method are partly shared between
  similar species and then cancel in part, so the intervals are an upper estimate.

S3, Zn coverage chosen on the other experiments (grid 0.05–0.95, everything else published):

| Model | numbers taken from these data | median error | mean | worst | within ±20 % |
|---|---|---|---|---|---|
| Microkinetic, as published | 0 | 22.7 % | 18.2 % | 30 % | 48 % |
| Microkinetic + Zn coverage from the reactor, one experiment out | 1 | 5.5 % | 8.0 % | 31 % | 94 % |
| Graaf 1988, published parameters | 0 | 6.6 % | 8.8 % | 29 % | 90 % |
| Power law fitted here, one experiment out | 4 | 3.9 % | 6.1 % | 23 % | 96 % |

Chosen value: 0.90 or 0.95 in every fold; the grid minimum is 0.90 (5.3 %), 0.95 gives 5.6 %.
Rule: **"as good as a fitted classical law" met** (5.5 % ≤ 10 %). **Not shown better than the
1988 law**: mean absolute error −0.8 points, 95 % interval [−3.2, +1.3]. Against the power law
fitted here: +1.8 points [−0.6, +4.1].

What limits this result:
* The idea came from these data (declared in the rule). Leaving experiments out guards the
  number, not the idea.
* The gain sits in one charge. Median error by charge, published → with the reactor number:
  charge 6 (35 periods) 23.6 % → 5.3 %; charge 12 (1 period) 29.0 % → 0.9 %; charge 5
  (12 periods) 9.1 % → 11.6 %, slightly worse.
* The chosen value lies at the edge of what the authors consider (0.90 is their value for feeds
  without CO₂); on their own fixed-bed runs 0.50 fits best. A Zn coverage that rises in strongly
  reducing gas is what Kuld et al. describe; these data are compatible with it and do not prove it.
* The H₂ order stays at 0.93 against 0.64, and the level at half the measured rate.

Gap after phase 3, largest first: (1) the level cannot come from atomic energies at today's
accuracy, so one calibration number per charge stays; (2) the H₂ order, tied to the R17 barrier
and to hydrogen on site (c); (3) whether the Zn coverage is a property of the gas or of the
charge, which these data cannot separate.
