# AI for Catalytic Reactors: saved results

The saved results of Project 5 of the series *AI in Chemical Engineering*: methanol synthesis in a laboratory
reactor and fluid catalytic cracking (FCC) in a refinery, three questions each. These are **our own result files**,
plus the laboratory runs we read from the plots of one open-access paper. No raw data of other authors is re-uploaded.

Project page: https://engmtaleb.github.io/chemai/catalytic-reactors/ ·
Code and write-up: https://github.com/EngMtaleb/chemai/tree/main/projects/p05_catalytic_reactors ·
Episode (Arabic): https://youtu.be/_acw86cEiD4

| File | What it holds | Question |
|---|---|---|
| `summary.json` | the six headline numbers, each with the file it comes from | all |
| `methanol1_activity_error_by_age.csv` | error of the catalyst activity against the age of the last control run: old number kept (`held`) and the sensor (`median`) | Methanol 1 |
| `methanol2_error_by_gas.csv` | error on each outlet gas for the physics alone (`baseline`) and each variant of the AI layer, 49 experiments | Methanol 2 |
| `methanol3_few_runs_curve.csv` | error in a third laboratory against the number of runs shown (5, 10, 20, 50), for each method | Methanol 3 |
| `fcc1_lab_runs.csv` | laboratory cracking runs read from the plots of Stratiev et al. (2026): feed, catalyst, catalyst-to-oil ratio, conversion, feed and catalyst properties. The test uses 176 of them (feeds 20 and 21 are left out) | FCC 1 |
| `fcc1_result.json` | the result of the FCC 1 test, as the notebook recomputes it | FCC 1 |
| `fcc2_result.json` | the result of the FCC 2 test on the last 72 days of a commercial unit, and the same test at five other sampling hours | FCC 2 |
| `fcc3_lab_to_unit.csv` | for three catalysts: the change of conversion measured in the unit, and three predictions of it | FCC 3 |

## Sources and licences

- **Methanol 1 and 2** — derived from "Methanol Synthesis in a Berty Reactor with CZA Catalyst", Edmond (Max Planck Society), DOI 10.17617/3.ANXNFF, CC BY 4.0.
- **Methanol 3** — computed on the runs of Slotboom et al., *Chem. Eng. J.* 389 (2020) 124181 (CC BY 4.0), with the mechanism of Campos et al., *React. Chem. Eng.* 6 (2021) 868.
- **FCC 1** — read by us from the plots of the supplementary material of Stratiev et al., *Processes* 14 (2026) 110 (CC BY): laboratory runs at LUKOIL Neftohim Burgas.
- **FCC 2** — computed on the CEP-FCC-Benchmark of Cao et al. (MIT): a commercial FCC unit of Parkland Refining, masked scale. The data itself is not here.
- **FCC 3** — the unit's measured changes are quoted from Stratiev et al., *ACS Omega* 6 (2021) 7626 (CC BY-NC-ND). Its tables are not republished here.

## Limits

A laboratory reactor is not a plant. FCC 2 follows a masked number of the unit that we make arrive once a day; it is not
coke on regenerated catalyst. FCC 3 rests on three catalysts of one refinery, and our way was built after the unit's
numbers were opened. Nothing here is operating advice for a particular unit.

Implementation assisted by AI tools; the engineering framing, interpretation and validation are the author's.
