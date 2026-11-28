# Project 5 — AI for Catalytic Reactors

A catalyst changes while it works. This project asks how to know its state from little data, on two
reactors and with public data only: methanol synthesis in a laboratory reactor, and fluid catalytic
cracking (FCC) in a refinery. Each part asks three questions; every result below is on real measurements.

> [!NOTE]
> The methanol reactor is a laboratory reactor, not a plant, and the FCC results come from one laboratory,
> one commercial unit and one refinery study. The numbers describe these data sets. Nothing here is
> operating advice for a particular unit.

## The six questions

| | Question | Our answer | Result (error, lower is better) |
|---|---|---|---|
| Methanol 1 | How active is the catalyst right now? | A sensor: a rate law, and a small AI on top. It reads the activity from the running data, with no control run. | **28 % → 3.4 %** when the last control run is four experiments old (old number kept → the sensor) |
| Methanol 2 | What will leave the reactor, minute by minute? | The reactor as a stirred tank with two reactions, tuned on the data; then a small AI on what the physics still misses. | **6.6 % → 4.8 %** over the four outlet gases (physics → physics + AI, 49 experiments) |
| Methanol 3 | Does it work in another laboratory, with only 5 runs? | Chemistry from the atoms (a published mechanism, 30 guesses of its uncertain numbers); the 5 runs keep the close guesses and an AI learns the gap. | **25.7 % against 34.5 %** for the AI alone, in a third laboratory |
| FCC 1 | A different catalyst is offered. What will it give, from one test run? | A learner that predicts from the properties of the catalyst and the feed, then corrects itself with the test run by a share it learnt. | **0.65 against 1.37 wt%** conversion for the simple rule (0.60 / 1.16 with two runs, 0.57 / 1.11 with three) |
| FCC 2 | A number arrives once a day. What is it now, between two samples? | A sensor that learns the change: from pairs of daily samples, how much the number moves when the signals move. | **46 % lower** than keeping the last sample (0.216 against 0.401, last 72 days of the unit) |
| FCC 3 | Does a laboratory result hold in the real unit? | A small heat-balanced model of the unit that learns, from other catalysts, how much of a laboratory difference reaches the unit. | **0.21 against 0.67 wt%** for "nothing changes" (4.0 for "as the laboratory says") |

What each test is:

- **Methanol 1 and 2** — experiments held out by group; the sensor is also checked on a catalyst charge it
  never saw. Details and the full record: [`methanol_activity/README.md`](methanol_activity/README.md).
- **Methanol 3** — train on one laboratory, choose on a second, test once on a third: 5 runs shown, 89 hidden,
  20 random draws. A later variant with pre-training on 300 simulated reactors reaches 18.6 %; it was thought
  of after the 25.7 % was scored, so it is not a blind result.
- **FCC 1** — leave one catalyst out with all its runs; inside each fold the learner chooses its model and its
  share from the other catalysts only. Better for 10 of 10 catalysts. Conversion only: the data has no other yield.
- **FCC 2** — time split 80 / 10 / 10. The sensor is given the true value once a day (1 row in 144) in every
  period; the other 143 only score it. The test period was opened once.
- **FCC 3** — three catalysts, each compared with the one in use; each is predicted with numbers learnt from the
  other two. The three simpler ways were fixed before the unit's numbers were opened; ours was built after.
  In one of the three cases a simpler way is closer than ours. One refinery: a small test.

## Data, and where it comes from

| Used for | Source | Licence | In this folder |
|---|---|---|---|
| Methanol 1, 2 | "Methanol Synthesis in a Berty Reactor with CZA Catalyst", Edmond (Max Planck Society), DOI 10.17617/3.ANXNFF: 64 experiments, 398 logged hours, three catalyst charges | CC BY 4.0 | derived tables |
| Methanol 3 | Campos et al., *React. Chem. Eng.* 6 (2021) 868: the mechanism (25 steps) and its table of laboratory runs | open access | the table of runs |
| Methanol 3 | Slotboom et al., *Chem. Eng. J.* 389 (2020) 124181, data set DOI 10.17632/fxwg9nbz2z.1: 94 runs | CC BY 4.0 | the runs (taken from a public mirror, see `methanol_atoms/PROGRAM.md`) |
| FCC 1 | Stratiev et al., *Processes* 14 (2026) 110, supplementary material: laboratory cracking runs at LUKOIL Neftohim Burgas | CC BY | the 176 runs we read from its plots (`fcc/real_q1_lab_runs/runs.csv`), 13 catalysts, 17 feeds |
| FCC 2 | Cao et al., CEP-FCC-Benchmark: a commercial FCC unit of Parkland Refining, 104,000 rows at 10 minutes, 15 signals, masked scale | MIT | not copied: clone it and set `CEP_FCC_DIR` |
| FCC 3 | Stratiev et al., *ACS Omega* 6 (2021) 7626: four catalysts in a laboratory unit and in the commercial unit | CC BY-NC-ND | **not included** (see below) |
| FCC, simulation | Santander et al., *Comput. Chem. Eng.* 164 (2022) 107900 (open FCC model); Chen et al., *Nat. Commun.* 16 (2025); ML-PSE FCCU data; Büchele, TU Wien, Zenodo 10.5281/zenodo.5549824 | MIT / CC BY 4.0 | derived files in `fcc/data` |

## What is in the folder

| Folder | What it holds |
|---|---|
| [`methanol_activity/`](methanol_activity/) | Methanol questions 1 and 2: the rate models, the activity sensor, the reactor model and its AI layer. Scripts, notebooks, figures, saved scores, and its own write-up. |
| [`methanol_atoms/`](methanol_atoms/) | Methanol question 3: the atom-scale mechanism, the 30 guesses, the few-runs tests on other laboratories, pre-training. |
| [`fcc/`](fcc/) | The Python port of the open FCC model, the simulated catalysts, the unit model (`unit2.py`) and the ways to read a laboratory report (`scout.py`, `blind.py`). |
| [`fcc/real_q1_lab_runs/`](fcc/real_q1_lab_runs/) | FCC question 1 on real runs: `dig.py` reads the published plots, `final_q1.py` is the learner and its test, `attack.py` compares the models inside it. |
| [`fcc/real_q2_commercial_unit/`](fcc/real_q2_commercial_unit/) | FCC question 2 on the real unit: `final.py` holds the three sensors and the test; `r1.py` … `r7a.py` are the rounds that led to it. |

Each part keeps a `PROGRAM.md`: the plan, the rule written before each run, and every result, including the
ones that did not work.

## What is not here, and why

- **The tables of the 2021 refinery study.** Its licence (CC BY-NC-ND) does not allow republishing them, so the
  typed tables stay out of the repository. `blind.py` and `unit2.py` therefore cannot be re-run from this folder
  alone; the results they gave are in `fcc/PROGRAM.md`.
- **The commercial-unit data.** It is public under MIT in its own repository; we link to it and do not copy it.
- **Large intermediate outputs** (several hundred MB of traces and fitted models). The scripts regenerate them.

## Its main limits

- A laboratory reactor is not a plant: the methanol results say what the method does on this reactor.
- FCC question 1 predicts conversion only. Six yields were tried in simulation only (`fcc/phase3.py`).
- FCC question 2 follows a masked number of the unit that we make arrive once a day; it is not coke on catalyst,
  for which we found no public plant data.
- FCC question 3 rests on four catalysts of one refinery.

Every line of code in this project was generated by Claude (Anthropic) and directed, checked and explained by
Eng. Mohammed Taleb.
