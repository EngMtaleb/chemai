# chemai

AI for process problems, built by a chemical engineer. Each project starts from a question a plant
actually asks, lets the physics shape what the model sees, and says where its answer stops being
reliable.

**Eng. Mohammed Taleb** · [LinkedIn](https://www.linkedin.com/in/mohammed-taleb-4b4195115/) ·
[Project pages](https://engmtaleb.github.io/chemai/)

## Distillation soft sensor

[![Distillation soft sensor](soft-sensor/og.png)](https://engmtaleb.github.io/chemai/soft-sensor/)

The lab checks the vapour pressure of the bottoms product about once a shift, and the result comes
1–3 hours after the sample. This estimates it from two readings the plant already has — one tray
temperature and the column pressure — with a 95% range and a warning when the conditions are outside
what it was tested on.

**[Project page](https://engmtaleb.github.io/chemai/soft-sensor/)** ·
[Try it live](https://engmtaleb.github.io/chemai/soft-sensor/#try) ·
[Write-up](projects/p01_soft_sensor/README.md) ·
[Validation record](docs/VALIDATION.md) ·
[Data exploration](docs/EDA.md)

Tested on a later operating campaign that ran at less than half the reboiler duty — never a random
split:

| Measure | Result |
|---|---:|
| R² | **0.980** |
| Mean absolute error | **0.645** |
| Interval coverage (95% nominal) | 94% |
| Error on points it flags as outside the tested conditions | 7.8× the rest |

**What it found**

- **The physics changed the input, not the model.** Writing temperature as `1/T`, the form Antoine's
  equation uses, cut the error by about a third (MAE 0.953 → 0.645). A simple Ridge model then beat
  Random Forest and XGBoost, and two inputs beat all twenty-one (R² 0.980 against 0.884).
- **Pressure needs temperature.** On its own, pressure scores R² −0.50; next to temperature it is
  essential.
- **The refusal is real.** The envelope check was tested, not assumed: the points it flags have a
  7.8× larger error.
- **Its main limit:** it under-predicts high values, so it is not an off-spec alarm.

## Control loop performance

[![Control loop performance](control-loops/og.png)](https://engmtaleb.github.io/chemai/control-loops/)

Which ten loops do I fix this week, and who fixes them? A diagnosis of PID loops from what a plant historian stores — the
setpoint, the measurement and the controller output — tested on 58 labelled real loops from two public archives.

**[Project page](https://engmtaleb.github.io/chemai/control-loops/)** ·
[Live service](https://chemai-tr2c.onrender.com/loops/) ·
[Episode on YouTube](https://youtu.be/BzPoTwKvNgE) ·
[Write-up](projects/p02_control_loops/README.md) ·
[Validation record](projects/p02_control_loops/VALIDATION.md)

- **F1 on the 58 real loops: 0.60 for the physics rule, 0.80 for the best of 29 methods** (a CNN with the valve's physics):
  22 of 26 sticky valves caught against 12, with 7 false alarms against 2.
- **Real data moved F1 more than any change of model:** with about forty real loops in training, the networks went from
  6–13 valves caught to 17–20.
- **Its main limit:** 58 labelled loops is a small test, and every 95 % range of the gain still includes zero. The rule stays
  in service; the CNN hybrid is the candidate to confirm.

## AI for RO

[![AI for RO](ai-for-ro/og.png)](https://engmtaleb.github.io/chemai/ai-for-ro/)

One seawater RO plant, two goals: see its fouling coming, and run on the sun. Public data only — one real plant's published
record, ten years of NASA sun and sea, public membrane datasheets — and our own models where the data stop.

**[Project page](https://engmtaleb.github.io/chemai/ai-for-ro/)** ·
[The deck](https://engmtaleb.github.io/chemai/ai-for-ro/deck/) ·
[Write-up](projects/p03_ai_for_ro/README.md) ·
[Notebooks](projects/p03_ai_for_ro/notebooks/)

- **No forecaster beat "no change" on the real record.** Ten methods, from simple rules to deep learning, under one declared
  test: none forecast a train's ΔP 1–14 days ahead better than "no change".
- **A model can still plan the cleanings.** On simulated plants, reading only the routine columns any plant logs, it kept
  about the same number of cleanings and cut the days above the cleaning limit by 90 % — a simulation, not a real plant.
- **A plant that follows the sun takes about 80 % of its power from it:** twice the demand in size, with panels and a tank of
  product water, and no battery.
- **Fouling costs little energy** — about 1 % more on a typical day — and the sun still carries the solar plant.

## Machine sound

[![AI anomaly detection for industrial pumps](machine-sound/og.png)](https://engmtaleb.github.io/chemai/machine-sound/)

Can a model that has only heard a healthy machine tell when it goes wrong? Anomaly detection for pumps, fans, valves and slide
rails from a microphone, on public recordings only: five families of methods, from a limit on one number to a fine-tuned
pre-trained audio model, on three public tests.

**[Project page](https://engmtaleb.github.io/chemai/machine-sound/)** ·
[The deck](https://engmtaleb.github.io/chemai/machine-sound/deck/) ·
[Episode on YouTube (Arabic)](https://youtu.be/VDpuYnyDXvE) ·
[Write-up](projects/p04_machine_sound/README.md) ·
[Notebooks](projects/p04_machine_sound/notebooks/) ·
[Kaggle notebook](https://www.kaggle.com/code/mohammedtaleb1/machine-sound-can-ai-hear-a-pump-going-wrong)

- **Known machines: 97.47 % mean AUC** on the DCASE 2020 evaluation set; the best of the challenge's 116 submissions has 94.69 %.
- **New operating conditions: 71.50 %** official score on DCASE 2022 (best team 70.97 %). **New machine types: 63.27 %** on
  DCASE 2025 (best team 61.63 %).
- **With the factory louder than the pump,** eight microphones lift the pump's AUC from 0.95 to 0.98.
- **Its main limit:** these are not challenge entries. The challenges are closed, and the system uses a pre-trained model the
  2020 and 2022 teams did not have; the two later results rest on choices made after a first scoring.

## AI for Catalytic Reactors

[![AI for Catalytic Reactors](catalytic-reactors/og.png)](https://engmtaleb.github.io/chemai/catalytic-reactors/)

A catalyst changes while it works: can we know its state from little data? Two reactors, public data only: methanol synthesis in
a laboratory reactor, and FCC in a refinery. Three questions each, every result on real measurements.

**[Project page](https://engmtaleb.github.io/chemai/catalytic-reactors/)** ·
[The deck](https://engmtaleb.github.io/chemai/catalytic-reactors/deck/) ·
[Write-up](projects/p05_catalytic_reactors/README.md) ·
[Notebooks](projects/p05_catalytic_reactors/README.md#notebooks)

- **Methanol:** catalyst activity read from the running data, error 28 % → 3.4 % when the last control run is four experiments old;
  the outlet minute by minute, 6.6 % → 4.8 % with a small AI on the physics; a new laboratory from 5 runs, 25.7 % against 34.5 %
  for the AI alone.
- **FCC:** a different catalyst from one laboratory run, 0.65 against 1.37 wt% conversion for the simple rule; a once-a-day number
  between two samples on a commercial unit, 46 % lower error than keeping the last sample; laboratory to unit, 0.21 against 0.67 wt%.
- **Its main limits:** a laboratory reactor is not a plant, and the laboratory-to-unit test rests on four catalysts of one refinery.

## Run it

```bash
pip install -e ".[dev]"
pytest tests -q            # 252 tests, no data needed
python -m chemai.api.run   # http://localhost:8000
```

```bash
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 450, "pressure": 228}'
```

```json
{"vapour_pressure": 38.8, "interval_lower": 35.84, "interval_upper": 41.75,
 "in_envelope": true, "distance": 1.26, "warning": null}
```

No endpoint returns a bare number: every answer carries its interval and the envelope check. The
deployed API is at [chemai-tr2c.onrender.com/docs](https://chemai-tr2c.onrender.com/docs) — free
hosting, so the first request after a quiet spell can take a minute.

Data is not committed. The soft sensor uses the public
[distillation-tower dataset](https://openmv.net/info/distillation-tower) from OpenMV.net.

## What's in the repository

```
chemai/        the package: physics features, models, uncertainty, envelope check, API
projects/      one folder per project: training script and write-up
docs/          validation record and data exploration
tests/         252 tests that run without any dataset
soft-sensor/   the soft sensor's project page, served by GitHub Pages
ai-for-ro/     the AI for RO deck, served by GitHub Pages
machine-sound/ the machine-sound deck, served by GitHub Pages
```

## How it is built

- **Limits are published.** Each tool states what it cannot do, next to the answer it gives.
- **Negative results are kept.** A model that lost to a simpler one is recorded with the number that
  shows it.
- **Every error found became a test.** `test_coefficient_sign_is_physical` fails if the model
  inverts against thermodynamics, `test_split_is_not_random` fails on leakage, and
  `test_rejects_celsius_temperature` catches the silent unit error.
- **A model carries its provenance.** The saved estimator records the library version that fitted
  it, and `/health` reports a mismatch.

These are deployed prototypes, not plant systems: no historian connection, no authentication, no
monitoring, no automatic retraining, no field validation.

*Implementation assisted by AI tools. The engineering framing, interpretation and validation are the
author's.*
