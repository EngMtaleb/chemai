# Project 9 — FCC Scout

Work in progress. See `PROGRAM.md` for the research map, the targets, the rules written before each
run and the results.

* `fccsim.py` — Python port of the reactor–regenerator section of the open FCC–fractionator model of
  Santander, Kuppuraj, Harrison and Baldea, *Comput. Chem. Eng.* 164 (2022) 107900
  (https://github.com/Baldea-Group/FCC-Fractionator), which follows McFarlane et al.
* `phase1.py`, `phase1_simulator.ipynb` — the port checked against the public simulated data set.
* `world.py`, `history.py`, `phase2.py`, `phase2_baselines.ipynb` — simulated catalysts and operating histories; baselines for
  two tasks (a new catalyst from a few test runs; coke on regenerated catalyst between laboratory samples).
* `phase3.py`, `phase3_fewshot.ipynb` — our method for a new catalyst from a few test runs: a learner pre-trained on
  simulated catalysts, with a range on every prediction.
* `phase5.py`, `phase5_repaired.ipynb` — the method with an old model learnt from data and expectations that can widen.
* `scout.py` — catalyst selection from laboratory numbers with a range (frozen before the blind test).
* `blind.py`, `phase5b_blind.ipynb` — the blind test on published refinery data (Stratiev et al., ACS Omega 2021; the typed tables
  are kept in `private/`, outside the public repository).
* `phase3b.py`, `phase3b_sensor.ipynb` — the coke sensor: physics-shaped features, retraining with every laboratory sample.
* `unit2.py`, `phase6_unit_model.ipynb` — a heat-balanced unit in four relations (conversion responds to catalyst-to-oil ratio, the
  regenerator to delta coke) and catalyst selection from laboratory numbers on it.
* `phase4.py`, `phase4_real_data.ipynb` — what the public real pilot data can and cannot confirm.
* `data/pilot15_real.csv`, `data/pilot_generated.csv`, `data/lab_simulated_bulk.csv` — derived from the repository of Chen, Xie, Xu and
  Zhang, *Nature Communications* 16 (2025) (MIT licence): the 15 real pilot points, the generated pilot rows, and the ten bulk
  outputs of the laboratory simulation.
* `data/NOC_*.csv` — simulated normal-operation files of the ML-PSE FCCU data set (MIT licence).
* `data/pilot_vgo_cofeed_tuwien.xlsx` — FCC pilot plant measurements, Büchele, TU Wien,
  Zenodo 10.5281/zenodo.5549824 (CC BY 4.0).
