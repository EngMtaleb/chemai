# Project 5 — AI for Catalytic Reactors

<p align="center">
  <a href="https://engmtaleb.github.io/chemai/catalytic-reactors/"><img src="../../catalytic-reactors/og.png" width="860" alt="The cover of the deck: AI for Catalytic Reactors, from a lab methanol reactor to the FCC unit. An FCC unit at dusk (an AI-generated illustration)."></a>
</p>

<p align="center">
  <b>A catalyst changes while it works. Can we know its state from little data?</b><br>
  Methanol synthesis in a laboratory reactor, and fluid catalytic cracking (FCC) in a refinery: three questions each.<br>
  Public data only — every result below is on real measurements.
</p>

<p align="center">
  <a href="https://engmtaleb.github.io/chemai/catalytic-reactors/"><b>🌐&nbsp; Project page</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://engmtaleb.github.io/chemai/catalytic-reactors/deck/"><b>▶&nbsp; Open the deck</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://youtu.be/_acw86cEiD4"><b>🎬&nbsp; Watch the episode (Arabic)</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="https://www.kaggle.com/code/mohammedtaleb1/ai-for-catalytic-reactors-six-questions"><b>⚡&nbsp; Run it on Kaggle</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#notebooks"><b>📓&nbsp; Notebooks</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#how-it-was-tested"><b>🧪&nbsp; How it was tested</b></a>
  &nbsp;&nbsp;·&nbsp;&nbsp;
  <a href="#data-and-sources"><b>📊&nbsp; Data</b></a>
</p>

<table>
  <tr>
    <td align="center" width="33%"><h2>28 % → 3.4 %</h2>error of the catalyst activity, read with no control run<br><sub>Methanol 1 · old number kept → the sensor, last control run four experiments old</sub></td>
    <td align="center" width="33%"><h2>6.6 % → 4.8 %</h2>error on the four outlet gases, minute by minute<br><sub>Methanol 2 · physics → physics + AI</sub></td>
    <td align="center" width="33%"><h2>25.7 % vs 34.5 %</h2>a new laboratory from 5 runs<br><sub>Methanol 3 · chemistry + AI against AI alone</sub></td>
  </tr>
  <tr>
    <td align="center"><h2>0.65 vs 1.37</h2>wt% error of the conversion of a different catalyst, from one test run<br><sub>FCC 1 · our learner against the simple rule</sub></td>
    <td align="center"><h2>46 % lower</h2>error of a once-a-day number, between two samples<br><sub>FCC 2 · a commercial unit, against keeping the last sample</sub></td>
    <td align="center"><h2>0.21 vs 0.67</h2>wt% error of the change of conversion, laboratory to unit<br><sub>FCC 3 · our way against "nothing changes"</sub></td>
  </tr>
</table>

> [!NOTE]
> The methanol reactor is a laboratory reactor, not a plant, and the FCC results come from one laboratory, one commercial unit and
> one refinery study. The numbers describe these data sets. Nothing here is operating advice for a particular unit. See
> [the limits](#limits).

---

## The question

A catalyst is a solid that speeds up a reaction on its surface. It is not used up, but it slowly loses activity, and sooner or
later a different one is offered. Measuring its state is exact and rare: a control run that stops the reactor's work, a
laboratory sample once a day, a few test runs before tonnes are bought. Between two measurements, the plant does not know.

Each question here is one form of that gap, and each answer is judged the same way: its error against the measured value,
next to the error of the simple thing a plant would do without it.

## The path

```mermaid
flowchart LR
    M["Part 1 · Methanol<br/>a laboratory reactor"] --> M1["1 · How active is the catalyst now?"]
    M --> M2["2 · What leaves the reactor, minute by minute?"]
    M --> M3["3 · Another laboratory, with 5 runs?"]
    F["Part 2 · FCC<br/>a refinery unit"] --> F1["1 · A different catalyst, from one test run?"]
    F --> F2["2 · A once-a-day number, between two samples?"]
    F --> F3["3 · Does a laboratory result hold in the unit?"]
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/six_questions_dark.png">
  <img alt="Six panels, one per question, each with the error of the comparison and of our answer. Methanol 1: old number kept 28.46 %, the sensor 3.35 %. Methanol 2: physics alone 6.65 %, physics + AI 4.79 %. Methanol 3: AI alone 34.5 %, chemistry + AI 25.7 %. FCC 1: simple rule 1.37 wt%, our learner 0.65. FCC 2: last sample kept 0.401, our sensor 0.216. FCC 3: nothing changes 0.67 wt%, our way 0.21." src="figures/six_questions_light.png" width="100%">
</picture>

## Part 1 · Methanol, in a laboratory reactor

| Question | Our answer | Result |
|---|---|---|
| **1 · How active is the catalyst right now?** | A sensor: a rate law, and a small AI (gradient boosting) on what the law gets wrong. It reads the activity from the running data, with no control run. | When the last control run is four experiments old, keeping the old number is off by **28 %**; with the sensor, **3.4 %**. |
| **2 · What will leave the reactor, minute by minute?** | The reactor as a stirred tank with two reactions, tuned on the whole outlet curve; then a guarded AI layer on the error of each gas. | Over the four outlet gases, **6.6 %** with the physics alone, **4.8 %** with the AI on top (49 experiments). |
| **3 · Does it work in another laboratory, with only 5 runs?** | A published mechanism built from the atoms (25 steps); 30 guesses of its uncertain numbers; the 5 runs keep the close guesses, and a Gaussian process learns the gap. | In a third laboratory, **25.7 %** against **34.5 %** for the AI alone. |

The full record of questions 1 and 2, with a template to use the sensor on other data:
[`methanol_activity/README.md`](methanol_activity/README.md). Question 3: [`methanol_atoms/PROGRAM.md`](methanol_atoms/PROGRAM.md).

## Part 2 · FCC, in a refinery

| Question | Our answer | Result |
|---|---|---|
| **1 · A different catalyst is offered. What will it give, from one test run?** | A learner that predicts the conversion from the properties of the catalyst and the feed (a Gaussian process), then corrects itself with the test run by a share it learnt. | **0.65 wt%** against **1.37** for the simple rule; 0.60 / 1.16 with two runs, 0.57 / 1.11 with three. Better for 10 of 10 catalysts. |
| **2 · A number arrives once a day. What is it now, between two samples?** | A sensor that learns the change: from pairs of daily samples, how much the number moves when the 15 signals move. Reading = last sample + predicted change. | On the last 72 days of a commercial unit, **0.216** against **0.401** for keeping the last sample: **46 % lower**. Better on 54 of 72 days. |
| **3 · Does a laboratory result hold in the real unit?** | A small heat-balanced model of the unit that learns, from other catalysts, how much of a laboratory difference reaches the unit: about half for activity, under a third for coke. | **0.21 wt%** against **0.67** for "nothing changes" and **4.0** for "as the laboratory says". Three catalysts of one refinery. |

Question 1 on real runs: [`fcc/real_q1_lab_runs/`](fcc/real_q1_lab_runs/). Question 2: [`fcc/real_q2_commercial_unit/`](fcc/real_q2_commercial_unit/).
Question 3 and the simulated unit: [`fcc/PROGRAM.md`](fcc/PROGRAM.md).

## What a plant should record to use this

This project did not test a plant, and nothing here promises a gain. It is only what each method needs:

| To record | What exactly | What it allows |
|---|---|---|
| 🧪 **Reference tests, with their exact time** | and continuous inlet and outlet compositions | an activity sensor |
| 🕒 **Laboratory samples, with the sampling time** | the time the sample was taken, not the time it was typed in | a sensor between samples |
| 🔁 **A record of every catalyst change** | laboratory numbers of the old and the new, and the unit before and after on a comparable feed | the unit's own share of a laboratory difference |
| 🛢️ **Feed quality with every period** | so that a change of feed is not read as a change of catalyst | fair comparisons |
| 📏 **Repeated runs at the same conditions** | to know how large the noise is | targets that mean something |

The data stays in the plant: each part gives the method on public data, and an engineer continues it on the plant's own.

## How it was tested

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
- **The plan came first.** Each part keeps a `PROGRAM.md`: the research map, the rule written before each run, and every
  result, including the ones that did not work.

## Limits

- **A laboratory reactor is not a plant.** The methanol results say what the method does on this reactor.
- **Methanol 3: the 18.6 % is not a blind result.** Pre-training on 300 simulated reactors lowers the error from 25.7 % to
  18.6 %, but it was thought of after the 25.7 % had been scored.
- **FCC 1 predicts conversion only.** The real runs hold no other yield. Six yields were tried in simulation only (`fcc/phase3.py`).
- **FCC 2 follows a masked number of the unit** that we make arrive once a day. It is not coke on regenerated catalyst, for
  which we found no public plant data.
- **FCC 3 rests on four catalysts of one refinery,** our way was built after the unit's numbers were opened, and in one of the
  three cases a simpler way is closer than ours.
- **The unit side of "half and a third" is not a direct measurement:** it is worked out from the measured conversion, coke yield
  and circulation with our unit model.

## Notebooks

| Part | Notebooks |
|---|---|
| Methanol 1 and 2 | [`methanol_activity/`](methanol_activity/): `phase1_rate_models` → `phase6_replay`, `final_system`, `external_benchmark`, `use_on_your_data` |
| Methanol 3 | [`methanol_atoms/`](methanol_atoms/): `phase1_classic` → `phase13_pretrained` (`phase7c_blind` is the third-laboratory test) |
| FCC | [`fcc/`](fcc/): `phase1_simulator` → `phase6_unit_model`; the two real-data questions are plain scripts in their folders |

## Run it on Kaggle

**No GPU, about one minute:** [`P05_Catalytic_Reactors_Six_Questions_Kaggle.ipynb`](kaggle/P05_Catalytic_Reactors_Six_Questions_Kaggle.ipynb) walks the six
questions in one notebook. It recomputes FCC 1 from the laboratory runs and checks the result against the saved file; the other five are read from
the result files our code saved. It is written for Kaggle: [the notebook, with its results](https://www.kaggle.com/code/mohammedtaleb1/ai-for-catalytic-reactors-six-questions) and
[the dataset of saved results](https://www.kaggle.com/datasets/mohammedtaleb1/ai-for-catalytic-reactors-saved-results). The same files are in [`kaggle/dataset/`](kaggle/dataset/).

## What is in this folder

| Folder | What it holds |
|---|---|
| [`methanol_activity/`](methanol_activity/) | Methanol questions 1 and 2: the rate models, the activity sensor, the reactor model and its AI layer. Scripts, notebooks, figures, saved scores, and its own write-up. |
| [`methanol_atoms/`](methanol_atoms/) | Methanol question 3: the atom-scale mechanism, the 30 guesses, the few-runs tests on other laboratories, pre-training. |
| [`fcc/`](fcc/) | The Python port of the open FCC model, the simulated catalysts, the unit model (`unit2.py`) and the ways to read a laboratory report (`scout.py`, `blind.py`). |
| [`fcc/real_q1_lab_runs/`](fcc/real_q1_lab_runs/) | FCC question 1 on real runs: `dig.py` reads the published plots, `final_q1.py` is the learner and its test, `attack.py` compares the models inside it. |
| [`fcc/real_q2_commercial_unit/`](fcc/real_q2_commercial_unit/) | FCC question 2 on the real unit: `final.py` holds the three sensors and the test; `r1.py` … `r7a.py` are the rounds that led to it. |
| [`results/summary.json`](results/summary.json) | The six headline numbers, each with the file it comes from. |
| [`figures/`](figures/) | The figure above and the script that draws it. |
| [`kaggle/`](kaggle/) | The Kaggle notebook and the dataset of saved results it reads. |

Not here, and why:

- **The tables of the 2021 refinery study.** Its licence (CC BY-NC-ND) does not allow republishing them, so the
  typed tables stay out of the repository. `blind.py` and `unit2.py` therefore cannot be re-run from this folder
  alone; the results they gave are in `fcc/PROGRAM.md`.
- **The commercial-unit data.** It is public under MIT in its own repository; we link to it and do not copy it.
- **Large intermediate outputs** (several hundred MB of traces and fitted models). The scripts regenerate them.

## Data and sources

| Used for | Source | Licence | In this folder |
|---|---|---|---|
| Methanol 1, 2 | "Methanol Synthesis in a Berty Reactor with CZA Catalyst", Edmond (Max Planck Society), DOI 10.17617/3.ANXNFF: 64 experiments, 398 logged hours, three catalyst charges | CC BY 4.0 | derived tables |
| Methanol 3 | Campos et al., *React. Chem. Eng.* 6 (2021) 868: the mechanism (25 steps) and its table of laboratory runs | open access | the table of runs |
| Methanol 3 | Slotboom et al., *Chem. Eng. J.* 389 (2020) 124181, data set DOI 10.17632/fxwg9nbz2z.1: 94 runs | CC BY 4.0 | the runs (taken from a public mirror, see `methanol_atoms/PROGRAM.md`) |
| FCC 1 | Stratiev et al., *Processes* 14 (2026) 110, supplementary material: laboratory cracking runs at LUKOIL Neftohim Burgas | CC BY | the 176 runs we read from its plots (`fcc/real_q1_lab_runs/runs.csv`), 13 catalysts, 17 feeds |
| FCC 2 | Cao et al., CEP-FCC-Benchmark: a commercial FCC unit of Parkland Refining, 104,000 rows at 10 minutes, 15 signals, masked scale | MIT | not copied: clone it and set `CEP_FCC_DIR` |
| FCC 3 | Stratiev et al., *ACS Omega* 6 (2021) 7626: four catalysts in a laboratory unit and in the commercial unit | CC BY-NC-ND | **not included** (see below) |
| FCC, simulation | Santander et al., *Comput. Chem. Eng.* 164 (2022) 107900 (open FCC model); Chen et al., *Nat. Commun.* 16 (2025); ML-PSE FCCU data; Büchele, TU Wien, Zenodo 10.5281/zenodo.5549824 | MIT / CC BY 4.0 | derived files in `fcc/data` |

Every line of code in this project was generated by Claude (Anthropic) and directed, checked and explained by
Eng. Mohammed Taleb.
