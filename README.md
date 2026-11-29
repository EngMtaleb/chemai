<p align="center">
  <a href="https://engmtaleb.github.io/chemai/"><img src="site/cards/banner.png" width="100%" alt="chemai: AI for process problems, built by a chemical engineer. Five projects: distillation soft sensor, control loop performance, AI for RO, machine sound, AI for catalytic reactors."></a>
</p>

<p align="center">
  <b>Eng. Mohammed Taleb</b>
  &nbsp;·&nbsp;
  <a href="https://engmtaleb.github.io/chemai/"><b>🌐&nbsp; Project pages</b></a>
  &nbsp;·&nbsp;
  <a href="https://www.linkedin.com/in/mohammed-taleb-4b4195115/"><b>LinkedIn</b></a>
</p>

Each project starts from a question a plant actually asks, lets the physics shape what the model sees, and says where its
answer stops being reliable. All of them use public data only.

## The projects

<table>
<tr>
<td width="56%"><a href="https://engmtaleb.github.io/chemai/soft-sensor/"><img src="site/cards/p01.png" alt="Project 1: Distillation soft sensor"></a></td>
<td>
<h3>1 · Distillation soft sensor</h3>
The lab checks the bottoms product about once a shift. This estimates its vapour pressure from two readings the plant already has, with a 95 % range and a warning when not to trust it.
<br><br>
<b><a href="https://engmtaleb.github.io/chemai/soft-sensor/">Project page</a></b> ·
<a href="https://engmtaleb.github.io/chemai/soft-sensor/#try">Try it live</a> ·
<a href="https://youtu.be/to7rz5QO7GI">Episode</a> ·
<a href="projects/p01_soft_sensor/README.md">Write-up</a> ·
<a href="docs/VALIDATION.md">Validation record</a>
</td>
</tr>
<tr>
<td width="56%"><a href="https://engmtaleb.github.io/chemai/control-loops/"><img src="site/cards/p02.png" alt="Project 2: Control loop performance"></a></td>
<td>
<h3>2 · Control loop performance</h3>
One sticking valve makes ten loops look faulty. A diagnosis from what a historian stores, tested on 58 labelled real loops against a physics rule.
<br><br>
<b><a href="https://engmtaleb.github.io/chemai/control-loops/">Project page</a></b> ·
<a href="https://chemai-tr2c.onrender.com/loops/">Live service</a> ·
<a href="https://youtu.be/BzPoTwKvNgE">Episode</a> ·
<a href="projects/p02_control_loops/README.md">Write-up</a>
</td>
</tr>
<tr>
<td width="56%"><a href="https://engmtaleb.github.io/chemai/ai-for-ro/"><img src="site/cards/p03.png" alt="Project 3: AI for RO"></a></td>
<td>
<h3>3 · AI for RO</h3>
One real plant's published record, ten years of sun and sea, and public membrane datasheets: can routine data warn of fouling, and how much of the plant can the sun carry?
<br><br>
<b><a href="https://engmtaleb.github.io/chemai/ai-for-ro/">Project page</a></b> ·
<a href="https://engmtaleb.github.io/chemai/ai-for-ro/deck/">Deck</a> ·
<a href="https://youtu.be/99dC_kYTlh8">Episode</a> ·
<a href="projects/p03_ai_for_ro/README.md">Write-up</a> ·
<a href="projects/p03_ai_for_ro/notebooks/">Notebooks</a>
</td>
</tr>
<tr>
<td width="56%"><a href="https://engmtaleb.github.io/chemai/machine-sound/"><img src="site/cards/p04.png" alt="Project 4: Machine sound"></a></td>
<td>
<h3>4 · Machine sound</h3>
A pump rarely fails, so the model learns the healthy sound only. Five families of methods on three public tests, from a limit on loudness to a pre-trained audio model.
<br><br>
<b><a href="https://engmtaleb.github.io/chemai/machine-sound/">Project page</a></b> ·
<a href="https://engmtaleb.github.io/chemai/machine-sound/deck/">Deck</a> ·
<a href="https://youtu.be/VDpuYnyDXvE">Episode (Arabic)</a> ·
<a href="https://www.kaggle.com/code/mohammedtaleb1/machine-sound-can-ai-hear-a-pump-going-wrong">Kaggle</a> ·
<a href="projects/p04_machine_sound/README.md">Write-up</a>
</td>
</tr>
<tr>
<td width="56%"><a href="https://engmtaleb.github.io/chemai/catalytic-reactors/"><img src="site/cards/p05.png" alt="Project 5: AI for Catalytic Reactors"></a></td>
<td>
<h3>5 · AI for Catalytic Reactors</h3>
Methanol synthesis in a laboratory reactor and FCC in a refinery: six questions about a catalyst's state, each answered on public real measurements.
<br><br>
<b><a href="https://engmtaleb.github.io/chemai/catalytic-reactors/">Project page</a></b> ·
<a href="https://engmtaleb.github.io/chemai/catalytic-reactors/deck/">Deck</a> ·
<a href="https://youtu.be/_acw86cEiD4">Episode (Arabic)</a> ·
<a href="https://www.kaggle.com/code/mohammedtaleb1/ai-for-catalytic-reactors-six-questions">Kaggle</a> ·
<a href="projects/p05_catalytic_reactors/README.md">Write-up</a>
</td>
</tr>
</table>

## Every project, the same way

Each project has a page built from one template, in the same seven steps:

| | Step | What it holds |
|---|---|---|
| 1 | **The problem** | three drawings, before any data or model |
| 2 | **Try it yourself** | the question, on the project's own data, before our answer |
| 3 | **The data** | every source, with its size and its licence |
| 4 | **The questions** | for each one: its data, its model, its result, how it was tested, its limit |
| 5 | **For a plant** | what a plant should record to use the method |
| 6 | **The limits** | where each answer stops |
| 7 | **The code** | the folders behind each result |

And the same three rules:

- **Limits are published.** Each tool states what it cannot do, next to the answer it gives.
- **Negative results stay.** A model that lost to a simpler rule is recorded with the number that shows it.
- **Tested on what the model never saw,** next to the simple thing a plant would do without it.

## What is in this repository

| Folder | What it holds |
|---|---|
| [`projects/`](projects/) | one folder per project: the write-up, the notebooks and scripts, the saved results |
| [`chemai/`](chemai/) | the shared Python package: data loaders, features, models, and the API of projects 1 and 2 |
| [`tests/`](tests/) | the tests of the package |
| [`docs/`](docs/) | the validation record and the data exploration of project 1 |
| [`site/`](site/) | the template, the content and the drawings the project pages are built from |
| `soft-sensor/` `control-loops/` `ai-for-ro/` `machine-sound/` `catalytic-reactors/` | the built project pages, served by GitHub Pages |

<details>
<summary><b>Run the package and the API</b></summary>

```bash
pip install -e ".[dev]"
pytest tests -q            # no data needed
python -m chemai.api.run   # http://localhost:8000
```

```bash
curl -X POST localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"temperature": 450, "pressure": 228}'
```

Rebuild the project pages after changing `site/content/`:

```bash
python site/build_console.py
```

</details>

---

These are deployed prototypes and teaching projects on public data, not plant systems.
Implementation assisted by AI tools; the engineering framing, interpretation and validation are the author's.
